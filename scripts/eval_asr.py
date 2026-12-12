"""Standardized held-out ASR benchmark evaluator for Tetu Synth ATC (TSA).

Evaluates a Hugging Face CTC (wav2vec2) or Whisper checkpoint on held-out real ATC corpora
($TSA_EVAL_DIR/atco2.parquet and uwb_test.parquet) and reports aviation-domain metrics:
WER, CER, Digit/Number WER, Very Hard (>=80% WER), and Callsign Exact & Token F1.

usage:
  python scripts/eval_asr.py --model Jzuluaga/wav2vec2-large-960h-lv60-self-en-atc-atcosim --corpora atco2,uwb
"""
import argparse
import io
import json
import os
import re
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_TSA = os.path.join(_ROOT, 'tsa')
for _d in (_TSA, _ROOT):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import soundfile as sf
import soxr

from tsa import atc_metrics as AM
from tsa import paths as P


def clean_eval_text(t):
    return ' '.join(re.sub(r'\[[^\]]*\]|<[^>]*>', ' ', str(t or '')).split())


def load_eval_parquet(parquet_path, max_samples=None, seed=5, min_words=3):
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    if max_samples and len(df) > max_samples:
        df = df.sample(max_samples, random_state=seed)
    items = []
    for _, row in df.iterrows():
        txt = clean_eval_text(row['text'])
        if len(txt.split()) < min_words:
            continue
        y, sr = sf.read(io.BytesIO(row['audio']['bytes']), dtype='float32')
        if y.ndim > 1:
            y = y.mean(1)
        if sr != 16000:
            y = soxr.resample(y, sr, 16000, quality='VHQ').astype(np.float32)
        items.append({'audio': y, 'text': txt})
    return items


def transcribe_ctc_batch(model, processor, wavs, device, batch_size=8):
    import torch

    hyps = []
    model.eval()
    for i in range(0, len(wavs), batch_size):
        chunk = []
        for x in wavs[i:i + batch_size]:
            x = np.asarray(x, np.float32)
            pk = float(np.abs(x).max())
            if pk > 1e-9:
                x = x / pk * 0.9
            x = np.concatenate([np.zeros(4800, np.float32), x, np.zeros(3200, np.float32)])
            chunk.append(x)
        inp = processor(chunk, sampling_rate=16000, padding=True, return_tensors='pt')
        input_values = inp.input_values.to(device)
        attn = inp.attention_mask.to(device) if 'attention_mask' in inp else None
        with torch.inference_mode():
            logits = model(input_values, attention_mask=attn).logits
        ids = logits.argmax(dim=-1)
        hyps.extend(h.lower() for h in processor.batch_decode(ids))
    return hyps


def evaluate_model_on_items(model, processor, items, device, batch_size=8, lang='en'):
    hyps = transcribe_ctc_batch(model, processor, [it['audio'] for it in items], device=device, batch_size=batch_size)
    pairs = [{'ref': it['text'], 'hyp': h, 'lang': lang} for it, h in zip(items, hyps)]
    return AM.evaluate_predictions(pairs, lang=lang)['overall'], pairs


def main(argv=None):
    ap = argparse.ArgumentParser(description='Evaluate a CTC ASR model on held-out real ATCO2 / UWB-ATCC corpora.')
    ap.add_argument('--model', default='Jzuluaga/wav2vec2-large-960h-lv60-self-en-atc-atcosim', help='HF model ID or local path')
    ap.add_argument('--corpora', default='atco2,uwb', help='Comma-separated held-out corpora (atco2,uwb)')
    ap.add_argument('--max-samples', type=int, default=300, help='Max samples per corpus (0 = all)')
    ap.add_argument('--batch-size', type=int, default=8, help='Inference batch size')
    ap.add_argument('--device', default=None, help='Device override (cuda/cpu)')
    ap.add_argument('--out', help='Optional JSON output path')
    args = ap.parse_args(argv)

    import torch
    from transformers import AutoModelForCTC, Wav2Vec2Processor

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if device == 'cpu':
        torch.set_num_threads(int(os.environ.get('TSA_ASR_THREADS', '2')))
    processor = Wav2Vec2Processor.from_pretrained(args.model)
    model = AutoModelForCTC.from_pretrained(args.model).to(device).eval()

    results = {'model': args.model, 'device': device, 'corpora': {}}
    for corp in [c.strip() for c in args.corpora.split(',') if c.strip()]:
        pq_path = P.eval_parquet(corp)
        items = load_eval_parquet(pq_path, max_samples=args.max_samples or None)
        summary, _ = evaluate_model_on_items(model, processor, items, device=device, batch_size=args.batch_size, lang='en')
        results['corpora'][corp] = summary
        print(f'[{corp}]', json.dumps(summary), flush=True)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        P.write_json(args.out, results, indent=2)
    return results


if __name__ == '__main__':
    main()
