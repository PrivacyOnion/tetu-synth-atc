"""End-to-end ASR fine-tuning & ablation benchmark for Tetu Synth ATC (TSA).

Proves downstream ASR impact by fine-tuning a neutral wav2vec2 CTC model (trained on ATCOSIM only)
exclusively on synthetic TSA speech with on-the-fly RadioAugment, then evaluating BEFORE vs AFTER
on strictly held-out real ATCO2 and UWB-ATCC recordings (zero target-corpus leakage).

Supports ablations:
  --mode full       : 40% ATCO2 / 40% UWB / 20% Wild on-the-fly radio4 augmentation
  --mode no_wild    : 50% ATCO2 / 50% UWB on-the-fly radio4 augmentation
  --mode clean_only : clean Piper TTS speech only (no radio4 channel)

usage:
  python scripts/train_asr_benchmark.py --out work/bench_full --num-train 800 --epochs 6 --mode full
"""
import argparse
import json
import os
import random
import sys
import time

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_TSA = os.path.join(_ROOT, 'tsa')
for _d in (_TSA, _ROOT):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import soundfile as sf

from tsa import atc_text as T
from tsa import gen as G3
from tsa import paths as P
from tsa import torch_augment as TA
from eval_asr import evaluate_model_on_items, load_eval_parquet


def build_clean_en_corpus(out_dir, num_samples, seed=2026):
    """Synthesize (or reload cached) clean English TSA speech with Piper ONNX (Synth4)."""
    meta_path = os.path.join(out_dir, 'clean_meta.json')
    wav_dir = os.path.join(out_dir, 'wav')
    os.makedirs(wav_dir, exist_ok=True)
    if os.path.exists(meta_path):
        rows = P.read_json(meta_path)
        if len(rows) >= num_samples:
            loaded = []
            for r in rows[:num_samples]:
                y, _ = sf.read(os.path.join(wav_dir, r['file']), dtype='float32')
                loaded.append({'audio': y, 'text': r['text'], 'role': r['role'], 'lang': 'en'})
            return loaded

    from tsa import gen4 as G

    synth = G.Synth4(P.MODELS_DIR)
    rows = []
    loaded = []
    u_seed = seed * 1000
    while len(rows) < num_samples and u_seed < seed * 1000 + 20 * num_samples:
        txt, segs, meta = T.sample(T.Gen(f'bench-en-{u_seed}'))
        u_seed += 1
        if meta['lang'] != 'en' or len(txt.split()) < 3:
            continue
        meta['text'] = txt
        got = None
        for att in range(3):
            try:
                rng = random.Random(f'voice-{u_seed}-{att}')
                acc = G3.choose_accent(meta, meta.get('cs_home', 'eu'), rng)
                y, _ = synth.tts(segs, 'en', acc, rng, meta)
                got = y
                break
            except Exception:
                continue
        if got is None:
            continue
        fn = f'tr_{len(rows):05d}.wav'
        sf.write(os.path.join(wav_dir, fn), got, 16000, subtype='PCM_16')
        rows.append({'file': fn, 'text': txt, 'role': meta['role'], 'lang': 'en', 'dur': round(len(got) / 16000, 3)})
        loaded.append({'audio': got, 'text': txt, 'role': meta['role'], 'lang': 'en'})
        if len(rows) % 100 == 0:
            print(f'[synth] {len(rows)}/{num_samples} clean EN utterances ready', flush=True)
    P.write_json(meta_path, rows, indent=1)
    return loaded


def make_augment(mode, seed):
    if mode == 'clean_only':
        return TA.RadioAugment(styles=('atco2',), weights=(1.0,), p_apply=0.0, seed=seed)
    if mode == 'no_wild':
        return TA.RadioAugment(styles=('atco2', 'uwb'), weights=(0.5, 0.5), p_apply=0.95, seed=seed)
    if mode == 'full':
        return TA.RadioAugment(styles=('atco2', 'uwb', 'wild'), weights=(0.4, 0.4, 0.2), p_apply=0.95, seed=seed)
    raise ValueError(f'Unknown ablation mode: {mode}')


def train_ctc(model, processor, train_items, augment, device, epochs=6, batch_size=8, lr=3e-5, seed=42):
    import torch
    from torch.utils.data import DataLoader

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(model, 'freeze_feature_encoder'):
        model.freeze_feature_encoder()
    model.config.ctc_zero_infinity = True
    model.config.mask_time_prob = 0.05
    model.config.mask_feature_prob = 0.0

    collator = TA.ATCRadioCollator(processor, augment=augment)
    loader = DataLoader(train_items, batch_size=batch_size, shuffle=True, collate_fn=collator)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    total_steps = max(1, len(loader) * epochs)
    warmup_steps = max(1, int(0.1 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        return max(0.05, float(total_steps - step) / float(max(1, total_steps - warmup_steps)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.startswith('cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    history = []
    step = 0
    for ep in range(epochs):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        t0 = time.time()
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            input_values = batch['input_values'].to(device)
            labels = batch['labels'].to(device)
            attn = batch['attention_mask'].to(device) if 'attention_mask' in batch else None
            with torch.amp.autocast('cuda', enabled=use_amp):
                out = model(input_values=input_values, attention_mask=attn, labels=labels)
                loss = out.loss
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ep_loss += float(loss.item())
            n_batches += 1
            step += 1
        avg_loss = round(ep_loss / max(1, n_batches), 4)
        sec = round(time.time() - t0, 1)
        history.append({'epoch': ep + 1, 'loss': avg_loss, 'sec': sec})
        print(f'  epoch {ep + 1}/{epochs} | loss={avg_loss:.4f} | {sec}s', flush=True)
    return history


def main(argv=None):
    ap = argparse.ArgumentParser(description='Fine-tune wav2vec2 on synthetic TSA and evaluate on held-out real ATCO2/UWB.')
    ap.add_argument('--base-model', default='Jzuluaga/wav2vec2-large-960h-lv60-self-en-atc-atcosim')
    ap.add_argument('--clean-dir', required=True, help='Directory for cached clean synthetic EN training WAVs')
    ap.add_argument('--out', required=True, help='Output directory for benchmark JSON report')
    ap.add_argument('--num-train', type=int, default=800, help='Number of clean EN training utterances')
    ap.add_argument('--epochs', type=int, default=6, help='Training epochs with on-the-fly RadioAugment')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--lr', type=float, default=3e-5)
    ap.add_argument('--mode', choices=['full', 'no_wild', 'clean_only'], default='full')
    ap.add_argument('--max-eval', type=int, default=300)
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args(argv)

    import torch
    from transformers import AutoModelForCTC, Wav2Vec2Processor

    os.makedirs(args.out, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'=== TSA ASR Benchmark | mode={args.mode} | device={device} ===', flush=True)

    train_items = build_clean_en_corpus(args.clean_dir, args.num_train, seed=args.seed)
    eval_sets = {
        corp: load_eval_parquet(P.eval_parquet(corp), max_samples=args.max_eval)
        for corp in ('atco2', 'uwb')
    }

    processor = Wav2Vec2Processor.from_pretrained(args.base_model)
    model = AutoModelForCTC.from_pretrained(args.base_model).to(device)

    baseline = {}
    for corp, items in eval_sets.items():
        baseline[corp], _ = evaluate_model_on_items(model, processor, items, device=device, batch_size=args.batch_size)
        print(f'[BASELINE {corp}]', json.dumps(baseline[corp]), flush=True)

    augment = make_augment(args.mode, seed=args.seed)
    history = train_ctc(model, processor, train_items, augment, device=device,
                        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed)

    after = {}
    for corp, items in eval_sets.items():
        after[corp], _ = evaluate_model_on_items(model, processor, items, device=device, batch_size=args.batch_size)
        print(f'[AFTER {args.mode} {corp}]', json.dumps(after[corp]), flush=True)

    report = {
        'base_model': args.base_model,
        'mode': args.mode,
        'num_train': len(train_items),
        'total_clean_min': round(sum(len(it['audio']) for it in train_items) / 16000 / 60, 2),
        'epochs': args.epochs,
        'lr': args.lr,
        'device': device,
        'baseline': baseline,
        'after': after,
        'history': history,
    }
    P.write_json(os.path.join(args.out, f'benchmark_{args.mode}.json'), report, indent=2)
    return report


if __name__ == '__main__':
    main()
