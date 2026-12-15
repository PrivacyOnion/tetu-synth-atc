"""Evaluate a Nemotron 3.5 ASR streaming checkpoint (HF hub id or local dir) on held-out real ATC.

The encoder is run with the cache-aware *chunked-limited* attention mask for the requested lookahead, which
is exactly what the model sees when streaming chunk by chunk, so the WER reported here is the streaming WER
at that latency (lookahead r -> latency (r+1)*80 ms: 0->80 ms, 1->160, 3->320, 6->560, 13->1120).

usage:
  python asr/eval_asr.py --model nvidia/nemotron-3.5-asr-streaming-0.6b --lookahead 6 --out runs/base
"""
import argparse
import io
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _d in (_HERE, _ROOT, os.path.join(_ROOT, 'tsa')):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import soundfile as sf
import soxr

from atc_norm import norm
from tsa import atc_metrics as AM

EVAL_DIR = os.environ.get('TSA_EVAL_DIR', os.path.join(os.path.dirname(_ROOT), 'evaldata'))
# atcosim = held-out generalisation check (Eurocontrol simulator speech, other speakers/conditions than the two
# radio benchmarks). Never used for training or model selection; it only tells us whether gains are UWB/ATCO2-specific.
CORPORA = {'atco2': 'atco2.parquet', 'uwb': 'uwb_test.parquet', 'atcosim': 'atcosim_test.parquet'}


def load_corpus(name, max_samples=0, seed=5):
    import pandas as pd
    df = pd.read_parquet(os.path.join(EVAL_DIR, CORPORA[name]))
    if max_samples and len(df) > max_samples:
        df = df.sample(max_samples, random_state=seed)
    items = []
    for _, row in df.iterrows():
        ref = norm(row['text'])
        if not ref:
            continue
        y, sr = sf.read(io.BytesIO(row['audio']['bytes']), dtype='float32')
        if y.ndim > 1:
            y = y.mean(1)
        if sr != 16000:
            y = soxr.resample(y, sr, 16000).astype(np.float32)
        items.append({'id': str(row['id']), 'audio': y, 'ref': ref})
    return items


def load_model(model_id, device='cuda', dtype='bfloat16'):
    import torch
    from transformers import AutoModelForRNNT, AutoProcessor
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForRNNT.from_pretrained(model_id, dtype=getattr(torch, dtype)).to(device).eval()
    return model, processor


def transcribe(model, processor, wavs, lookahead=6, language='en-US', batch_size=16, max_new_tokens=None):
    import torch
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    order = np.argsort([-len(w) for w in wavs])          # length-sorted batches: less padding
    hyps = [None] * len(wavs)
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        batch = [np.asarray(wavs[j], np.float32) for j in idx]
        processor.set_num_lookahead_tokens(lookahead)
        inp = processor(batch, sampling_rate=16000, language=language, return_tensors='pt')
        inp = {k: v for k, v in inp.items() if torch.is_tensor(v)}
        inp = {k: (v.to(device, dtype) if v.is_floating_point() else v.to(device)) for k, v in inp.items()}
        with torch.inference_mode():
            out = model.generate(**inp, num_lookahead_tokens=lookahead, return_dict_in_generate=True)
        texts = processor.batch_decode(out.sequences, skip_special_tokens=True)
        for j, t in zip(idx, texts):
            hyps[j] = t
    return hyps


def score(items, hyps):
    from atc_norm import spellfix
    pairs = [{'ref': it['ref'], 'hyp': norm(h), 'raw': h, 'id': it['id']} for it, h in zip(items, hyps)]
    summ = AM.evaluate_predictions(pairs, lang='en')['overall']
    fixed = [{'ref': spellfix(p['ref']), 'hyp': spellfix(p['hyp']), 'id': p['id']} for p in pairs]
    summ['wer_fix_pct'] = AM.evaluate_predictions(fixed, lang='en')['overall']['wer_pct']   # typo-corrected refs
    return summ, pairs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='nvidia/nemotron-3.5-asr-streaming-0.6b')
    ap.add_argument('--corpora', default='atco2,uwb')
    ap.add_argument('--lookahead', default='6', help='comma list of right contexts (0,1,3,6,13)')
    ap.add_argument('--language', default='en-US')
    ap.add_argument('--max-samples', type=int, default=0)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--blank-bias', type=float, default=0.0, help='added to the blank logit at decoding')
    ap.add_argument('--out', default=None)
    args = ap.parse_args(argv)

    model, processor = load_model(args.model)
    if args.blank_bias:   # < 0 favours emitting: fewer empty outputs / deletions on short clips (run6 autopsy: -0.5)
        import torch
        with torch.no_grad():
            model.joint.head.bias[model.config.blank_token_id] += args.blank_bias
    res = {'model': args.model, 'language': args.language, 'results': {}}
    data = {c: load_corpus(c, args.max_samples) for c in args.corpora.split(',')}
    for la in [int(x) for x in args.lookahead.split(',')]:
        for c, items in data.items():
            t0 = time.time()
            hyps = transcribe(model, processor, [it['audio'] for it in items], la, args.language, args.batch_size)
            summ, pairs = score(items, hyps)
            summ['sec'] = round(time.time() - t0, 1)
            summ['latency_ms'] = (la + 1) * 80
            res['results'][f'{c}@{la}'] = summ
            print(f'[{c} lookahead={la} ({(la + 1) * 80} ms)]', json.dumps(summ), flush=True)
            if args.out:
                os.makedirs(args.out, exist_ok=True)
                with open(os.path.join(args.out, f'hyps_{c}_{la}.jsonl'), 'w', encoding='utf-8') as f:
                    for p in pairs:
                        f.write(json.dumps(p) + '\n')
    if args.out:
        with open(os.path.join(args.out, 'eval.json'), 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=2)
    return res


if __name__ == '__main__':
    main()
