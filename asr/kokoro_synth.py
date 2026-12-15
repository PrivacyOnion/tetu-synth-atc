"""Second neural TTS engine: Kokoro-82M (hexgrad, Apache-2.0) driven by TSA phraseology.

Why (run6 autopsy): a linear probe separates real radio from Piper+radio4 at 100 % from the first encoder layer, and
the strongest timbre cue is the vocoder's spectral flux. One more independent acoustic model breaks that single
signature. Kokoro ships ~50 voices (US/UK English plus es/fr/hi/it/ja/pt/zh speakers); a speaker here is a random
convex blend of two voice embeddings, so every utterance gets a new voice, and blending an English voice with a
non-English one gives accented English. Rates are faster than read speech: real ATC is ~4.8 words/s of active speech.

Only CLEAN audio is written (manifest rows with always_fly=true): the trainer renders a fresh radio channel each time.
With --qc-model every utterance is re-recognised and its WER stored as qc_wer (training drops qc_wer > QC_MAX_WER).

usage:  python asr/kokoro_synth.py --out synth/kokoro --num 10000
"""
import argparse
import json
import os
import random
import re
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

ENGLISH = {
    'a': ['af_heart', 'af_alloy', 'af_aoede', 'af_bella', 'af_jessica', 'af_kore', 'af_nicole', 'af_nova', 'af_river',
          'af_sarah', 'af_sky', 'am_adam', 'am_echo', 'am_eric', 'am_fenrir', 'am_liam', 'am_michael', 'am_onyx', 'am_puck'],
    'b': ['bf_alice', 'bf_emma', 'bf_isabella', 'bf_lily', 'bm_daniel', 'bm_fable', 'bm_george', 'bm_lewis'],
}
FOREIGN = ['ef_dora', 'em_alex', 'ff_siwis', 'hf_alpha', 'hf_beta', 'hm_omega', 'hm_psi', 'if_sara', 'im_nicola',
           'jf_alpha', 'jf_gongitsune', 'jf_nezumi', 'jf_tebukuro', 'jm_kumo', 'pf_dora', 'pm_alex',
           'zf_xiaobei', 'zf_xiaoni', 'zf_xiaoxiao', 'zf_xiaoyi', 'zm_yunjian', 'zm_yunxi', 'zm_yunxia', 'zm_yunyang']
ACRO = {'klm', 'csa', 'ils', 'vor', 'ndb', 'rnp', 'tma', 'ctr', 'dme', 'gps', 'ifr', 'vfr', 'atc', 'sid', 'rvr', 'qnh',
        'qfe', 'tcas', 'fms', 'eta', 'etd', 'lpv', 'ga'}


def tts_text(segs):
    """TSA segments -> one TTS string: spelled letters / acronyms upper-cased so the G2P spells them."""
    parts = []
    for seg in segs:
        t = re.sub(r'\b([a-z])(?: ([a-z]))+\b', lambda m: m.group(0).upper(), seg[1])
        parts.append(' '.join(' '.join(w.upper()) if w in ACRO else w for w in t.split(' ')))
    s = ' '.join(parts).strip().strip(',')
    return (s[:1].upper() + s[1:] + '.') if s else s


def trim(y, sr=16000, margin=0.04):
    """Cut Kokoro's leading/trailing silence (the trainer's radio channel adds its own lead-in / squelch tail)."""
    env = np.convolve(np.abs(y), np.ones(160) / 160, mode='same')
    act = np.flatnonzero(env > 0.02 * (env.max() + 1e-9))
    if not len(act):
        return y
    m = int(margin * sr)
    return y[max(0, act[0] - m):min(len(y), act[-1] + m)]


def pick_voice(rng, p_foreign):
    """Two-voice blend. With p_foreign one side is a non-English speaker (accented English), else US/UK only."""
    lang = 'a' if rng.random() < 0.6 else 'b'
    v1 = rng.choice(ENGLISH[lang])
    v2 = rng.choice(FOREIGN) if rng.random() < p_foreign else rng.choice(ENGLISH['a'] + ENGLISH['b'])
    w = rng.uniform(0.25, 0.85) if v2 in FOREIGN else rng.uniform(0.2, 0.8)
    return lang, v1, v2, round(w, 2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--num', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--prefix', default='kok')
    ap.add_argument('--p-foreign', type=float, default=0.6, help='share of voices blended with a non-English speaker')
    ap.add_argument('--speed-shift', type=float, default=0.15, help='added to the sampled speaking rate')
    ap.add_argument('--qc-model', default='nvidia/nemotron-3.5-asr-streaming-0.6b', help="'' to disable inline ASR QC")
    ap.add_argument('--qc-batch', type=int, default=48)
    a = ap.parse_args(argv)

    import torch
    from kokoro import KPipeline
    from tsa import atc_text as T

    os.makedirs(os.path.join(a.out, 'audio'), exist_ok=True)
    man_path = os.path.join(a.out, 'manifest.jsonl')
    done = set()
    if os.path.exists(man_path):
        with open(man_path, encoding='utf-8') as f:
            done = {json.loads(l)['uid'] for l in f if l.strip()}
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    pipes = {k: KPipeline(lang_code=k, repo_id='hexgrad/Kokoro-82M', device=dev) for k in ('a', 'b')}
    vcache = {}

    def voice(name):
        if name not in vcache:
            vcache[name] = pipes['a'].load_voice(name)
        return vcache[name]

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
            hs = E.transcribe(qc[0], qc[1], [x['y'] for x in pend], 13, 'en-US', 48)
            for i, h in enumerate(hs):
                ref = _norm(pend[i]['text']).split()
                qcw[i] = round(M4.wer_counts(ref, _norm(h).split())[0] / max(1, len(ref)), 3)
        for x, qw in zip(pend, qcw):
            fn = os.path.join(a.out, 'audio', f'{x["uid"]}.flac')
            sf.write(fn, x['y'], 16000, subtype='PCM_16')
            man.write(json.dumps({'audio_filepath': fn, 'clean': fn, 'always_fly': True,
                                  'duration': round(len(x['y']) / 16000, 3), 'text': x['text'], 'tts': x['tts'],
                                  'target_lang': 'en-US', 'lang': 'en', 'role': x['role'], 'scenario': x['scenario'],
                                  'voice': x['label'], 'speed': x['speed'], 'uid': x['uid'], 'engine': 'kokoro',
                                  'qc_wer': qw}) + '\n')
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
        lang, v1, v2, w = pick_voice(rng, a.p_foreign)
        sp = a.speed_shift + (rng.uniform(1.0, 1.25) if meta['role'] == 'atco' else rng.uniform(0.95, 1.2))
        tts = tts_text(segs)
        try:
            vt = voice(v1) * w + voice(v2) * (1 - w)
            chunks = [np.asarray(r.audio, np.float32).reshape(-1) for r in pipes[lang](tts, voice=vt, speed=sp,
                                                                                        split_pattern=None)
                      if r.audio is not None]
        except Exception as e:                  # one bad item must not kill the run
            print('item failed:', repr(e)[:200], flush=True)
            continue
        if not chunks:
            continue
        y = soxr.resample(np.concatenate(chunks), 24000, 16000).astype(np.float32)
        y = trim(y)
        if len(y) < 8000:
            continue
        pend.append({'uid': uid, 'y': y / (np.abs(y).max() + 1e-9) * 0.9, 'text': text, 'tts': tts,
                     'role': meta['role'], 'scenario': meta.get('scenario'), 'label': f'kokoro:{v1}+{v2}:{w}',
                     'speed': round(sp, 3)})
        if len(pend) >= a.qc_batch:
            flush()
    flush()
    print('done', n_ok, flush=True)


if __name__ == '__main__':
    main()
