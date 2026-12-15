"""English TSA phraseology with Parler-TTS v1 (Apache-2.0). Write clean FLAC for on-the-fly radio.

Colab A100, from the repo root in a shell with the existing Nemotron Python 3.13 environment.
Parler's GitHub setup.py pins transformers==4.46.1. Keep the venv separate and unactivated
so the persistent QC subprocess uses the original Transformers 5.x interpreter.

    python -m pip install uv
    python -m uv venv --seed --python 3.13 /content/parler
    P=/content/parler/bin/python
    "$P" -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
    "$P" -m pip install git+https://github.com/huggingface/parler-tts.git soundfile soxr audioop-lts
    "$P" asr/parler_synth.py --out synth/parler --num 10000 --qc-python "$(command -v python)"

Use --model parler-tts/parler-tts-mini-v1 for Mini. Use a distinct prefix or output per model.
The v1 cards don't promise accent control. LibriTTS-R has accent metadata, but its captions
can omit it and MLS descriptions lack that field. Only request experimental accent wording
explicitly (e.g. --accent German --accent British). Treat pace and accent as prompts, not labels.
"""
import argparse
import contextlib
import json
import os
import random
import subprocess
import sys
import time


# Named voices from Parler INFERENCE.md. Anonymous prompts leave the speaker identity open.
SPEAKERS = {
    'male': 'Jon Gary Mike Will Eric Patrick Jerry Jordan Rick Bill James Yann David Jason Aaron Tom Bruce'.split(),
    'female': 'Lea Jenna Laura Alisa Rose Lauren Karen Emily Anna Brenda Barbara Eileen Joy Naomie Tina Carol Rebecca'.split(),
}


def sample_description(rng, accents=()):
    gender = rng.choice(('male', 'female'))
    name = rng.choice(SPEAKERS[gender]) if rng.random() < 0.3 else None
    subject = name or f'A {gender} speaker'
    pitch = rng.choice(('very low', 'low', 'moderate', 'high'))
    # Real ATC averages ~4.8 words/s of active speech. Bias the prompt toward the fast end.
    rate = rng.choices(('slightly fast', 'fast', 'very fast'), weights=(1, 3, 6))[0]
    tone = rng.choice(('monotone', 'slightly expressive', 'expressive and animated'))
    accent = rng.choice(accents) if accents else None
    article = 'an' if accent and accent[0].lower() in 'aeiou' else 'a'
    hint = f' with {article} {accent} accent' if accent else ''
    quality = rng.choice(('very clear', 'clear', 'slightly noisy'))
    distance = rng.choice(('very close-sounding', 'close-sounding', 'distant-sounding'))
    description = (f"{subject}'s voice is {tone}, with a {pitch} pitch. "
                   f"The speaker talks{hint} at a {rate} pace. "
                   f"The recording is {quality} and {distance}.")
    return {'description': description, 'voice': f'parler:{name or gender}', 'accent': accent}


def qc_worker(model_id):
    """Read finished FLACs in the ASR environment. Reserve stdout for one JSON reply per batch."""
    replies = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        import soundfile as sf
        import eval_asr as E
        from atc_norm import norm
        from tsa.metrics4 import wer_counts

        model, processor = E.load_model(model_id)
        for line in sys.stdin:
            batch = json.loads(line)
            wavs = [sf.read(row['clean'], dtype='float32')[0] for row in batch]
            hyps = E.transcribe(model, processor, wavs, 13, 'en-US', len(batch))
            scores = []
            for row, hyp in zip(batch, hyps, strict=True):
                edits, words = wer_counts(norm(row['text']).split(), norm(hyp).split())
                scores.append(round(edits / words, 3))
            print(json.dumps(scores), file=replies, flush=True)


def synthesize(model, tokenizer, batch):
    import torch

    desc = tokenizer([x['description'] for x in batch], padding=True, return_tensors='pt').to('cuda')
    prompt = tokenizer([x['tts'] for x in batch], padding=True, return_tensors='pt').to('cuda')
    # Allow pauses and slower-than-requested speech (2 words/s plus 2 s), up to 30 s.
    words = max(len(x['tts'].split()) for x in batch)
    frames = int(model.audio_encoder.config.frame_rate * min(30, 2 + words / 2))
    with torch.inference_mode():
        out = model.generate(input_ids=desc.input_ids, attention_mask=desc.attention_mask,
                             prompt_input_ids=prompt.input_ids, prompt_attention_mask=prompt.attention_mask,
                             do_sample=True, max_new_tokens=frames, return_dict_in_generate=True)
    audio = out.sequences.float().cpu().numpy()
    return [y[:n] for y, n in zip(audio, out.audios_length, strict=True)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--num', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--prefix', default='par')
    ap.add_argument('--model', default='parler-tts/parler-tts-large-v1')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--accent', action='append', help='experimental accent adjective, repeat to sample a pool')
    ap.add_argument('--qc-model', default='nvidia/nemotron-3.5-asr-streaming-0.6b', help="'' to disable inline ASR QC")
    ap.add_argument('--qc-python', default='python', help='Python with Transformers 5.x for Nemotron')
    ap.add_argument('--qc-batch', type=int, default=32)
    a = ap.parse_args(argv)
    if min(a.batch_size, a.qc_batch) < 1 or a.num < 0:
        ap.error('batch sizes must be positive and --num nonnegative')

    os.makedirs(os.path.join(a.out, 'audio'), exist_ok=True)
    man_path = os.path.join(a.out, 'manifest.jsonl')
    stem = f'{a.prefix}{a.seed}_'
    done = set()
    if os.path.exists(man_path):
        with open(man_path, encoding='utf-8') as f:
            done = {json.loads(line)['uid'] for line in f if line.strip()}
    n_ok = sum(uid.startswith(stem) for uid in done)
    if n_ok >= a.num:
        print('done', n_ok)
        return

    import numpy as np
    import soundfile as sf
    import soxr
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer
    if __package__:
        from .kokoro_synth import trim, tts_text
    else:
        from kokoro_synth import trim, tts_text
    from tsa import atc_text as T

    tokenizer = AutoTokenizer.from_pretrained(a.model, padding_side='left')
    model = ParlerTTSForConditionalGeneration.from_pretrained(a.model).to('cuda', dtype=torch.bfloat16).eval()
    torch.manual_seed(a.seed)
    idx, empty_batches, seconds, t0 = 0, 0, 0.0, time.monotonic()
    with open(man_path, 'a', encoding='utf-8') as man, contextlib.ExitStack() as stack:
        qc = None
        if a.qc_model:
            qc = stack.enter_context(subprocess.Popen(
                [a.qc_python, __file__, '--qc-worker', a.qc_model],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding='utf-8'))
        while n_ok < a.num:
            pending = []
            while len(pending) < min(a.qc_batch, a.num - n_ok):
                uid = f'{stem}{idx:07d}'
                idx += 1
                if uid in done:
                    continue
                seed = f'{a.prefix}-{a.seed}-{idx}'
                text, segs, meta = T.sample(T.Gen(seed))
                if meta['lang'] != 'en' or not text.strip():
                    continue
                pending.append({'uid': uid, 'text': text, 'tts': tts_text(segs), 'role': meta['role'],
                                'scenario': meta.get('scenario'), **sample_description(random.Random(seed), a.accent)})

            pending.sort(key=lambda x: len(x['tts'].split()))  # reduce autoregressive padding
            rows = []
            for i in range(0, len(pending), a.batch_size):
                batch = pending[i:i + a.batch_size]
                for row, wav in zip(batch, synthesize(model, tokenizer, batch), strict=True):
                    if len(wav) < 2:
                        continue
                    y = trim(soxr.resample(wav, model.config.sampling_rate, 16000).astype(np.float32))
                    if len(y) < 8000 or not np.isfinite(y).all() or not y.any():
                        continue
                    fn = os.path.join(a.out, 'audio', row['uid'] + '.flac')
                    sf.write(fn, y / (np.abs(y).max() + 1e-9) * 0.9, 16000, subtype='PCM_16')
                    rows.append({**row, 'audio_filepath': fn, 'clean': fn, 'always_fly': True,
                                 'duration': round(len(y) / 16000, 3), 'target_lang': 'en-US', 'lang': 'en',
                                 'engine': 'parler', 'model': a.model, 'speed': None, 'accent_strength': None})
            if not rows:
                empty_batches += 1
                if empty_batches >= 3:
                    raise RuntimeError('No usable audio in three consecutive batches')
                continue
            empty_batches = 0
            scores = [None] * len(rows)
            if qc is not None:
                print(json.dumps(rows), file=qc.stdin, flush=True)
                reply = qc.stdout.readline()
                if not reply:
                    raise RuntimeError('Nemotron QC exited without scores. Check --qc-python and --qc-model.')
                scores = json.loads(reply)
            for row, score in zip(rows, scores, strict=True):
                man.write(json.dumps({**row, 'qc_wer': score}) + '\n')
                seconds += row['duration']
            man.flush()
            n_ok += len(rows)
            elapsed = time.monotonic() - t0
            print(f'{n_ok}/{a.num} utts | {elapsed / 60:.1f} min | {seconds / elapsed:.2f}x real time', flush=True)
    print('done', n_ok, a.model, flush=True)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--qc-worker']:
        qc_worker(sys.argv[2])
    else:
        main()
