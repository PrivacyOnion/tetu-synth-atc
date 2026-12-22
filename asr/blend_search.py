"""Weight-space search: per-zone interpolation between a fine-tuned checkpoint and a reference (the pretrained base).

Synthetic fine-tuning damages the low encoder layers (real-speech acoustics) more than the upper ones: run19 blended
50 % with the base in layers 0-7 and kept fully fine-tuned in 16-23 beat a uniform 85/15 blend (dev 17.5 vs 18.3 %).
This script searches such profiles instead of guessing them. Every candidate is built in memory, so nothing is written
to disk except the winner. It is scored with the real decoder (beam + n-gram LM, edge padding) on the pooled UWB-train
dev subsets, because greedy and LM rankings disagree (85/15 is worse greedy, better with the LM).

Zones (share of the fine-tuned checkpoint; 1 - share comes from the reference):
  sub  = encoder subsampling front-end     low  = encoder.layers.0-7
  mid  = encoder.layers.8-15               high = encoder.layers.16-23
  rest = everything else (projectors, predictor, joint)

usage:
  python asr/blend_search.py --model runs/r/best --ref nvidia/nemotron-3.5-asr-streaming-0.6b \
      --grid 'sub=1.0;low=0.3,0.5,0.7;mid=0.85;high=0.85,1.0;rest=0.85' --lm /content/lm/tsa6.pkl \
      --dev-seeds 11,12 --save-best runs/r/bsearch
"""
import argparse
import itertools
import json
import os
import re
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ZONES = ('sub', 'low', 'mid', 'high', 'rest')


def zone_of(key, n_layers=24):
    """Zone of a parameter name; layers are split in three equal stacks (0-7 / 8-15 / 16-23 for 24 layers)."""
    if 'subsampling' in key or 'pre_encode' in key:
        return 'sub'
    m = re.search(r'encoder\.layers\.(\d+)\.', key)
    if m:
        i, third = int(m.group(1)), n_layers // 3
        return 'low' if i < third else ('mid' if i < 2 * third else 'high')
    return 'rest'


def parse_grid(spec):
    """'low=0.3,0.5;high=1.0' -> list of dicts over every zone (missing zones = 1.0, i.e. fine-tuned)."""
    vals = {z: [1.0] for z in ZONES}
    for part in filter(None, (p.strip() for p in spec.split(';'))):
        z, _, v = part.partition('=')
        z = z.strip()
        if z not in vals:
            raise ValueError(f'unknown zone {z!r}, expected one of {ZONES}')
        vals[z] = [float(x) for x in v.split(',')]
        if any(not 0.0 <= x <= 1.5 for x in vals[z]):
            raise ValueError(f'share out of range in {part!r}')
    return [dict(zip(ZONES, combo)) for combo in itertools.product(*(vals[z] for z in ZONES))]


def blend_state(ft, ref, shares, n_layers=24):
    """{key: tensor}: shares[zone] * ft + (1 - shares[zone]) * ref for float tensors present in both with the
    same shape; anything else is taken from ft. Shares above 1 extrapolate away from the reference."""
    out = {}
    for k, v in ft.items():
        r = ref.get(k)
        if r is None or r.shape != v.shape or not v.is_floating_point():
            out[k] = v
            continue
        w = shares[zone_of(k, n_layers)]
        out[k] = v if w == 1.0 else (w * v.float() + (1.0 - w) * r.to(v.device).float()).to(v.dtype)
    return out


def check_keys(ft, ref, model_keys, n_layers=24):
    """Refuse a search that cannot work: checkpoint keys unknown to the model, or a reference that shares too
    few blendable tensors with the checkpoint (e.g. different key prefixes), in which case every profile would
    score the same weights. Returns {zone: number of blendable tensors}."""
    unknown = [k for k in ft if k not in model_keys]
    if unknown:
        raise RuntimeError(f'{len(unknown)} checkpoint keys unknown to the model, e.g. {unknown[:3]}')
    per_zone = {z: 0 for z in ZONES}
    floats = [k for k, v in ft.items() if v.is_floating_point()]
    for k in floats:
        r = ref.get(k)
        if r is not None and r.shape == ft[k].shape:
            per_zone[zone_of(k, n_layers)] += 1
    if sum(per_zone.values()) < 0.9 * len(floats):
        raise RuntimeError(f'reference matches only {sum(per_zone.values())}/{len(floats)} float tensors: {per_zone}')
    return per_zone


def load_safetensors_dir(path):
    from safetensors.torch import load_file
    if not os.path.isdir(path):
        from huggingface_hub import snapshot_download
        path = snapshot_download(path)
    sd = {}
    for f in sorted(os.listdir(path)):
        if f.endswith('.safetensors'):
            sd.update(load_file(os.path.join(path, f)))
    if not sd:
        raise FileNotFoundError(f'no .safetensors in {path}')
    return sd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, help='fine-tuned checkpoint dir')
    ap.add_argument('--ref', default='nvidia/nemotron-3.5-asr-streaming-0.6b', help='reference dir or HF id')
    ap.add_argument('--grid', default='sub=1.0;low=0.3,0.5,0.7;mid=0.85;high=0.85,1.0;rest=0.85',
                    help='keep sub=1.0 when the run used --freeze-pre (its front-end equals the base)')
    ap.add_argument('--lm', default='')
    ap.add_argument('--lm-weight', type=float, default=0.15)
    ap.add_argument('--len-bonus', type=float, default=0.8)
    ap.add_argument('--beam', type=int, default=4, help='4 for the search; re-check the winner at beam 8')
    ap.add_argument('--lookahead', default='6')
    ap.add_argument('--dev-seeds', default='11,12')
    ap.add_argument('--n', type=int, default=800)
    ap.add_argument('--dev-atcosim', type=int, default=0, help='ATCOSIM-train clips added to the dev set (macro-average over radios)')
    ap.add_argument('--dev-tartan', type=int, default=0, help='human-reviewed TartanAviation clips added to the dev set (max)')
    ap.add_argument('--pad-start', type=float, default=0.5)
    ap.add_argument('--pad-end', type=float, default=0.3)
    ap.add_argument('--pad-db', type=float, default=-60.0)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--out', default='', help='jsonl of every candidate (default MODEL/../blend_search.jsonl)')
    ap.add_argument('--save-best', default='', help='write the best blend here (HF dir + tokenizer.model)')
    a = ap.parse_args(argv)

    import torch
    import eval_asr as E
    import lm_decode as L
    import sentencepiece as spm
    import train_nemotron as TR

    configs = parse_grid(a.grid)
    model, processor = E.load_model(a.model)
    sp = spm.SentencePieceProcessor(model_file=os.path.join(a.model, 'tokenizer.model'))
    lm = L.load_lm(a.lm) if a.lm else None
    dev = next(model.parameters()).device
    ft = {k: v.to(dev) for k, v in load_safetensors_dir(a.model).items()}
    ref = {k: v.to(dev) for k, v in load_safetensors_dir(a.ref).items()}
    n_layers = len(model.encoder.layers)
    print('blendable tensors per zone:', check_keys(ft, ref, set(model.state_dict()), n_layers), flush=True)
    items = TR.load_dev_multi(a.n, a.dev_seeds, a.dev_atcosim, a.dev_tartan)
    wavs = L.pad_wavs([it['audio'] for it in items], a.pad_start, a.pad_end, a.pad_db)
    las = [int(x) for x in a.lookahead.split(',')]
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.model)), 'blend_search.jsonl')
    print(f'{len(configs)} candidates, {len(items)} dev clips (seeds {a.dev_seeds}), lookahead {las}', flush=True)
    results, best = [], None
    with open(out, 'a', encoding='utf-8') as log:
        for c in configs:
            t = time.time()
            res = model.load_state_dict(blend_state(ft, ref, c, n_layers), strict=False)
            if res.unexpected_keys:
                raise RuntimeError(f'unexpected keys on load: {res.unexpected_keys[:3]}')
            model.eval()
            wer, per = {}, {}
            for la in las:
                encs = L.encode(model, processor, wavs, la, a.batch)
                hyps = L.run_decode(model, sp, encs, batch=a.batch, lm=lm, lm_weight=a.lm_weight if lm else 0.0,
                                    len_bonus=a.len_bonus, beam=a.beam)
                wer[la], per[la] = TR.macro_wer(items, hyps)
                del encs
            rec = dict(shares=c, wer=wer, per_source=per, mean=round(sum(wer.values()) / len(wer), 3), sec=round(time.time() - t))
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(dict(rec, model=a.model, ref=a.ref, beam=a.beam, lm=a.lm)) + '\n')
            log.flush()
            results.append(rec)
            if best is None or rec['mean'] < best['mean']:
                best = rec
    print('BEST ' + json.dumps(best), flush=True)
    if a.save_best:
        model.load_state_dict(blend_state(ft, ref, best['shares'], n_layers), strict=False)
        model.save_pretrained(a.save_best)
        processor.save_pretrained(a.save_best)
        shutil.copy(os.path.join(a.model, 'tokenizer.model'), os.path.join(a.save_best, 'tokenizer.model'))
        with open(os.path.join(a.save_best, 'blend.json'), 'w') as f:
            json.dump(dict(best, model=a.model, ref=a.ref), f, indent=1)
        print(f'saved {a.save_best}', flush=True)
    del ft, ref
    torch.cuda.empty_cache()
    return best


if __name__ == '__main__':
    main()
