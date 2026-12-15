"""ASR round-trip quality gate for zero-shot TTS output (skipped / repeated / garbled words).

Transcribes the CLEAN audio with an ASR model (default: base Nemotron, 1.12 s lookahead), scores WER against the
TSA transcript and writes manifest_qc.jsonl with the rows under --max-wer. Prints stats per voice family so
accents the TTS cannot render intelligibly can be down-weighted.

usage: python asr/qc_tts.py /content/synth/omni1/manifest.jsonl --max-wer 0.35
"""
import argparse
import collections
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

import numpy as np
import soundfile as sf

from atc_norm import norm
from tsa import metrics4 as M4


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('manifest')
    ap.add_argument('--model', default='nvidia/nemotron-3.5-asr-streaming-0.6b')
    ap.add_argument('--max-wer', type=float, default=0.35)
    ap.add_argument('--lookahead', type=int, default=13)
    ap.add_argument('--batch', type=int, default=48)
    a = ap.parse_args(argv)
    import eval_asr as E
    rows = [json.loads(l) for l in open(a.manifest, encoding='utf-8') if l.strip()]
    model, proc = E.load_model(a.model)
    out_path = os.path.join(os.path.dirname(a.manifest), 'manifest_qc.jsonl')
    keep, stats = [], collections.defaultdict(list)
    for i in range(0, len(rows), 512):
        chunk = rows[i:i + 512]
        wavs = [sf.read(r['clean'], dtype='float32')[0] for r in chunk]
        langs = sorted({r['target_lang'] for r in chunk})
        hyps = [None] * len(chunk)
        for lg in langs:
            ix = [j for j, r in enumerate(chunk) if r['target_lang'] == lg]
            hs = E.transcribe(model, proc, [wavs[j] for j in ix], a.lookahead, lg, a.batch)
            for j, h in zip(ix, hs):
                hyps[j] = h
        for r, h in zip(chunk, hyps):
            ref = norm(r['text']).split()
            err, n = M4.wer_counts(ref, norm(h).split())
            w = err / max(1, n)
            r['qc_wer'] = round(w, 3)
            r['qc_hyp'] = norm(h)
            fam = r.get('voice', '?').split(':')
            fam = ':'.join(fam[:2]) if fam[0] == 'clone' else (fam[0] + ':' + (fam[-1].split(', ')[-1] if 'accent' in fam[-1] else 'none'))
            stats[fam].append(w)
            if w <= a.max_wer:
                keep.append(r)
        print(f'{min(i + 512, len(rows))}/{len(rows)} scored, kept {len(keep)}', flush=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        for r in keep:
            f.write(json.dumps(r) + '\n')
    print(f'kept {len(keep)}/{len(rows)} ({100 * len(keep) / max(1, len(rows)):.1f} %) -> {out_path}')
    for k, v in sorted(stats.items(), key=lambda kv: -len(kv[1])):
        v = np.array(v)
        print(f'  {k:32s} n={len(v):5d} medWER={np.median(v):.2f} keep={np.mean(v <= a.max_wer):.2f}')


if __name__ == '__main__':
    main()
