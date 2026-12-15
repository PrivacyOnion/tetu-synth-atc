"""Third neural TTS engine: Chatterbox (Resemble AI, MIT) zero-shot cloning driven by TSA phraseology.

Why: OmniVoice and Kokoro still leave a linear probe separating synthetic from real radio speech (run6 autopsy).
Chatterbox is an autoregressive speech-token LM + flow-matching vocoder, a third independent acoustic signature,
and it clones a speaker from a few seconds of audio: cloning the VoxPopuli CC0 prompts (cs, sk, pl, hu, de, ...)
gives L1-accented English. Expressiveness and pacing are randomised per utterance (exaggeration, cfg_weight).
Outputs keep Chatterbox's built-in Perth watermark.

Only CLEAN audio is written (manifest rows with always_fly=true): the trainer renders a fresh radio channel each time.
With --qc-model every utterance is re-recognised and its WER stored as qc_wer (training drops qc_wer > QC_MAX_WER).
Generation is sequential (about real time on an A100): run several processes with different --seed.

usage:  python asr/chatterbox_synth.py --out synth/cbx --num 2000 --prompts prompts --seed 1
"""
import argparse
import json
import os
import random
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _d in (_ROOT, os.path.join(_ROOT, 'tsa'), _HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import soundfile as sf
import soxr

from kokoro_synth import trim, tts_text

# L1 prompt pools and their share (Central-European airspace first, then the rest of Europe / accented English)
POOL_W = {'cs': 3.0, 'sk': 2.0, 'pl': 1.5, 'hu': 1.2, 'de': 1.5, 'ro': 1.0, 'nl': 0.8, 'fr': 1.0, 'it': 1.0, 'es': 1.0,
          'en_accented': 2.0}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--num', type=int, default=1000)
    ap.add_argument('--prompts', required=True, help='dir with prompts.jsonl (VoxPopuli CC0 speaker prompts)')
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--prefix', default='cbx')
    ap.add_argument('--qc-model', default='nvidia/nemotron-3.5-asr-streaming-0.6b', help="'' to disable inline ASR QC")
    ap.add_argument('--qc-batch', type=int, default=32)
    a = ap.parse_args(argv)

    import torch
    from chatterbox.tts import ChatterboxTTS
    from tsa import atc_text as T

    os.makedirs(os.path.join(a.out, 'audio'), exist_ok=True)
    man_path = os.path.join(a.out, f'manifest.{a.seed}.jsonl')
    done = set()
    if os.path.exists(man_path):
        with open(man_path, encoding='utf-8') as f:
            done = {json.loads(l)['uid'] for l in f if l.strip()}
    pools = {}
    with open(os.path.join(a.prompts, 'prompts.jsonl'), encoding='utf-8') as f:
        for l in f:
            p = json.loads(l)
            p['wav'] = os.path.join(a.prompts, p['wav'])
            pools.setdefault(p['lang'], []).append(p)
    langs = [k for k in POOL_W if k in pools]
    model = ChatterboxTTS.from_pretrained(device='cuda')
    qc = None
    if a.qc_model:
        import eval_asr as E
        from atc_norm import norm as _norm
        from tsa import metrics4 as M4
        qc = E.load_model(a.qc_model)

    man = open(man_path, 'a', encoding='utf-8')
    pend, n_ok, idx, t0 = [], len(done), 0, time.time()

    def flush():
        nonlocal n_ok
        if not pend:
            return
        qcw = [None] * len(pend)
        if qc is not None:
            hs = E.transcribe(qc[0], qc[1], [x['y'] for x in pend], 13, 'en-US', 32)
            for i, h in enumerate(hs):
                ref = _norm(pend[i]['text']).split()
                qcw[i] = round(M4.wer_counts(ref, _norm(h).split())[0] / max(1, len(ref)), 3)
        for x, qw in zip(pend, qcw):
            fn = os.path.join(a.out, 'audio', f'{x["uid"]}.flac')
            sf.write(fn, x['y'], 16000, subtype='PCM_16')
            man.write(json.dumps({'audio_filepath': fn, 'clean': fn, 'always_fly': True,
                                  'duration': round(len(x['y']) / 16000, 3), 'text': x['text'], 'tts': x['tts'],
                                  'target_lang': 'en-US', 'lang': 'en', 'role': x['role'], 'scenario': x['scenario'],
                                  'voice': x['label'], 'uid': x['uid'], 'engine': 'chatterbox', 'qc_wer': qw}) + '\n')
            n_ok += 1
        man.flush()
        pend.clear()
        print(f'{n_ok}/{a.num} utts | {(time.time() - t0) / 60:.1f} min', flush=True)

    while n_ok + len(pend) < a.num:
        uid = f'{a.prefix}{a.seed}_{idx:07d}'
        idx += 1
        if uid in done:
            continue
        rng = random.Random(f'{a.prefix}-{a.seed}-{idx}')
        text, segs, meta = T.sample(T.Gen(f'{a.prefix}-{a.seed}-{idx}'))
        if meta['lang'] != 'en' or not text.strip():
            continue
        lg = rng.choices(langs, weights=[POOL_W[k] for k in langs])[0]
        p = rng.choice(pools[lg])
        ex, cfg = round(rng.uniform(0.3, 0.8), 2), round(rng.uniform(0.25, 0.6), 2)
        tts = tts_text(segs)
        try:
            with torch.inference_mode():
                wav = model.generate(tts, audio_prompt_path=p['wav'], exaggeration=ex, cfg_weight=cfg)
        except Exception as e:                  # one bad item must not kill the run
            print('item failed:', repr(e)[:200], flush=True)
            continue
        y = soxr.resample(wav.squeeze().float().cpu().numpy(), model.sr, 16000).astype(np.float32)
        y = trim(y)
        if len(y) < 8000 or len(y) > 25 * 16000:
            continue
        pend.append({'uid': uid, 'y': y / (np.abs(y).max() + 1e-9) * 0.9, 'text': text, 'tts': tts,
                     'role': meta['role'], 'scenario': meta.get('scenario'),
                     'label': f'chatterbox:{lg}:{p.get("speaker")}:ex{ex}:cfg{cfg}'})
        if len(pend) >= a.qc_batch:
            flush()
    flush()
    print('done', n_ok, flush=True)


if __name__ == '__main__':
    main()
