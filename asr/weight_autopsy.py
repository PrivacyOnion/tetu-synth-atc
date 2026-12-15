"""Weight-space autopsy of a fine-tuned checkpoint vs its base model (run on the GPU VM, cheap).

Writes a JSON + markdown report: per-tensor relative change, delta spectrum (top singular values,
effective rank), NaN/Inf, BatchNorm running-stat drift (synthetic-domain miscalibration risk),
and token-level drift of the decoder embedding / joint output rows.

usage: python asr/weight_autopsy.py --ft runs/r1/best --out runs/r1/autopsy [--base runs/r0/best]
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import torch
from safetensors.torch import load_file


def load_sd(path):
    files = sorted(glob.glob(os.path.join(path, '*.safetensors')))
    sd = {}
    for f in files:
        sd.update(load_file(f))
    return sd


def base_dir(model_id):
    if os.path.isdir(model_id):
        return model_id
    from huggingface_hub import snapshot_download
    return snapshot_download(model_id, allow_patterns=['*.safetensors', '*.json'])


def group_of(name):
    m = re.search(r'layers\.(\d+)\.', name)
    layer = int(m.group(1)) if m else -1
    kind = 'other'
    for k in ('feed_forward1', 'feed_forward2', 'self_attn', 'conv', 'norm', 'subsampling', 'pre_encode', 'decoder', 'joint',
              'embed', 'lstm', 'prompt', 'lm_head'):
        if k in name:
            kind = k
            break
    return layer, kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ft', required=True)
    ap.add_argument('--base', default='nvidia/nemotron-3.5-asr-streaming-0.6b')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ft, base = load_sd(a.ft), load_sd(base_dir(a.base))
    rows, missing = [], sorted(set(base) ^ set(ft))
    bn = []
    for n, w in ft.items():
        if n not in base:
            continue
        b = base[n].to(dev).float()
        f = w.to(dev).float()
        r = dict(name=n, shape=list(f.shape), dtype=str(w.dtype))
        r['nonfinite'] = int((~torch.isfinite(f)).sum())
        d = f - b
        bn_, dn = b.norm().item(), d.norm().item()
        r.update(base_norm=bn_, delta_norm=dn, rel=dn / (bn_ + 1e-12), max_abs=f.abs().max().item() if f.numel() else 0.0)
        if 'running_mean' in n or 'running_var' in n:
            r['bn_ratio_mean'] = (f / (b.abs() + 1e-6)).mean().item() if 'running_var' in n else None
            bn.append(r)
        if f.ndim == 2 and min(f.shape) > 1 and dn > 0:
            s = torch.linalg.svdvals(d)
            p = s / s.sum()
            r['delta_top_sv'] = s[:5].tolist()
            r['delta_eff_rank'] = float(torch.exp(-(p * (p + 1e-12).log()).sum()))
            r['delta_top1_energy'] = float((s[0] ** 2 / (s ** 2).sum()))
            sb = torch.linalg.svdvals(b)
            sf = torch.linalg.svdvals(f)
            r['spec_norm_base'], r['spec_norm_ft'] = sb[0].item(), sf[0].item()
        rows.append(r)

    agg = defaultdict(lambda: [0.0, 0.0, 0])
    for r in rows:
        k = group_of(r['name'])
        agg[k][0] += r['delta_norm'] ** 2
        agg[k][1] += r['base_norm'] ** 2
        agg[k][2] += 1
    by_group = sorted(({'layer': k[0], 'kind': k[1], 'rel': (v[0] / (v[1] + 1e-12)) ** 0.5, 'n': v[2]} for k, v in agg.items()),
                      key=lambda x: (x['kind'], x['layer']))

    # token-level drift: rows of vocab-sized matrices
    tok = {}
    try:
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=os.path.join(a.ft, 'tokenizer.model'))
        V = sp.get_piece_size()
        for r in rows:
            n = r['name']
            if r['shape'] and r['shape'][0] in (V, V + 1) and len(r['shape']) == 2:
                b, f = base[n].to(dev).float(), ft[n].to(dev).float()
                drift = (f - b).norm(dim=1) / (b.norm(dim=1) + 1e-6)
                piece = lambda i: sp.id_to_piece(i) if i < V else '<blank>'  # noqa: E731
                top = torch.topk(drift, 40)
                tok[n] = dict(top=[(piece(int(i)), round(float(v), 4)) for v, i in zip(top.values, top.indices)],
                              median=float(drift.median()),
                              blank=round(float(drift[V]), 4) if drift.numel() > V else None,
                              probe={w: [(sp.id_to_piece(i), round(float(drift[i]), 4)) for i in sp.encode(w)]
                                     for w in ('praha', 'radar', 'ahoj', 'rhein', 'by', 'bye', 'flight level', 'lufthansa', 'squawk')})
    except Exception as e:  # noqa: BLE001
        tok['error'] = repr(e)

    rows.sort(key=lambda r: -r['rel'])
    rep = dict(n_tensors=len(rows), key_mismatch=missing[:50], nonfinite=[r['name'] for r in rows if r['nonfinite']],
               top_rel_change=rows[:40], by_group=by_group, batchnorm=bn, token_drift=tok,
               low_rank_deltas=sorted([r for r in rows if 'delta_eff_rank' in r], key=lambda r: r['delta_eff_rank'])[:25])
    json.dump(rep, open(os.path.join(a.out, 'autopsy.json'), 'w'), indent=1, default=float)
    with open(os.path.join(a.out, 'autopsy.md'), 'w') as fo:
        fo.write(f"# weight autopsy {a.ft} vs {a.base}\n\nkey mismatch: {missing[:20]}\nnon-finite tensors: {rep['nonfinite']}\n\n")
        fo.write('## relative change by group (layer, kind)\n')
        for g in by_group:
            fo.write(f"{g['kind']:14s} L{g['layer']:3d} rel={g['rel']:.4f} n={g['n']}\n")
        fo.write('\n## top-40 tensors by relative change\n')
        for r in rows[:40]:
            fo.write(f"{r['rel']:.4f} {r['name']} {r['shape']} eff_rank={r.get('delta_eff_rank', '-')}\n")
        fo.write('\n## BatchNorm running stats drift\n')
        for r in bn:
            fo.write(f"{r['rel']:.4f} {r['name']} var_ratio={r.get('bn_ratio_mean')}\n")
        fo.write('\n## token drift\n' + json.dumps(tok, indent=1)[:20000])
    print(open(os.path.join(a.out, 'autopsy.md')).read()[:6000])


if __name__ == '__main__':
    main()
