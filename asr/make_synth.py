"""Parallel TSA synthetic corpus builder for ASR fine-tuning (NeMo-style JSONL manifest + FLAC).

Each utterance is synthesised ONCE (Piper/VITS + L2 accent transfer, tsa.gen4) and then rendered through
K independent physical VHF AM channel realisations (tsa.radio4: atco2 / uwb / wild), so K x the audio
diversity costs 1 x TTS. The clean render is kept too (--keep-clean) for on-the-fly augmentation.

usage:
  python asr/make_synth.py --out ../synth/v1 --num 20000 --workers 12 --renders 2
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')     # must precede numpy import: N workers x N BLAS threads thrashes the VM
import argparse
import json
import random
import sys
import time
import multiprocessing as mp

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _d in (_ROOT, os.path.join(_ROOT, 'tsa')):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import soundfile as sf

LANG_TAG = {'en': 'en-US', 'fr': 'fr-FR'}


def _worker(args_tuple):
    wid, a = args_tuple
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    import onnxruntime  # noqa: F401  (import before torch-free TSA modules)
    from tsa import atc_text as T, gen as G3, gen4 as G, radio4 as R4, paths as P

    synth = G.Synth4(P.MODELS_DIR)
    styles = a.styles.split(',')
    sw = np.array([float(x) for x in a.style_weights.split(',')], dtype=np.float64)
    sw /= sw.sum()
    chans = {s: R4.Channel(style=s) for s in styles}
    adir = os.path.join(a.out, 'audio')
    os.makedirs(adir, exist_ok=True)
    shard = os.path.join(a.out, f'manifest.w{wid:02d}.jsonl')
    done, idx = 0, wid
    if os.path.exists(shard):                       # resume: same --workers, continue after the last uid
        with open(shard, encoding='utf-8') as f:
            uids = {json.loads(l)['uid'] for l in f if l.strip()}
        if uids:
            done = len(uids)
            idx = max(int(u.rsplit('_', 1)[1]) for u in uids) + a.workers
    man = open(shard, 'a', encoding='utf-8')
    prev = None
    rng = np.random.default_rng(a.seed * 1000 + wid + 7919 * done)
    t0 = time.time()
    while done < a.per_worker:
        uid = f'{a.prefix}{a.seed}_{idx:07d}'
        idx += a.workers
        gen = T.Gen(f'{a.prefix}-{a.seed}-{idx}')
        text, segs, meta = T.sample(gen)
        lang = meta['lang']
        if lang == 'fr' and random.Random(uid).random() > a.fr_keep:
            continue
        if not text.strip():
            continue
        meta['text'] = text
        y = None
        for att in range(3):
            try:
                r = random.Random(f'voice-{uid}-{att}')
                acc = G3.choose_accent(meta, meta.get('cs_home', 'eu'), r)
                y, _ = synth.tts(segs, lang, acc, r, meta)
                break
            except Exception:
                y = None
        if y is None or len(y) < 4000 or len(y) > 16000 * 20:
            continue
        y = np.asarray(y, np.float32)
        if a.keep_clean:
            fn = os.path.join(adir, f'{uid}_c.flac')
            sf.write(fn, y / (np.abs(y).max() + 1e-9) * 0.9, 16000, subtype='PCM_16')
        for k in range(a.renders):
            st = styles[int(rng.choice(len(styles), p=sw))]
            try:
                z, info = chans[st](y, rng, role=meta['role'], interferer=prev)
            except Exception:
                continue
            z = np.asarray(z, np.float32)
            z = z / (np.abs(z).max() + 1e-9) * 0.9
            fn = os.path.join(adir, f'{uid}_{k}.flac')
            sf.write(fn, z, 16000, subtype='PCM_16')
            man.write(json.dumps({
                'audio_filepath': os.path.abspath(fn), 'duration': round(len(z) / 16000, 3), 'text': text,
                'target_lang': LANG_TAG[lang], 'lang': lang, 'role': meta['role'], 'style': st,
                'sub': info.get('subprofile'), 'scenario': meta.get('scenario'), 'uid': uid,
                'clean': os.path.abspath(os.path.join(adir, f'{uid}_c.flac')) if a.keep_clean else None,
            }) + '\n')
        man.flush()
        prev = y
        done += 1
        if done % 200 == 0 and wid == 0:
            print(f'[w0] {done}/{a.per_worker} utts, {done / (time.time() - t0):.2f} utt/s per worker', flush=True)
    man.close()
    return done


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--num', type=int, default=1000, help='number of distinct TTS utterances')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--renders', type=int, default=2, help='radio realisations per utterance')
    ap.add_argument('--styles', default='atco2,uwb,wild')
    ap.add_argument('--style-weights', default='0.4,0.4,0.2')
    ap.add_argument('--fr-keep', type=float, default=0.25, help='fraction of French samples kept (Piper FR voices)')
    ap.add_argument('--keep-clean', action='store_true')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--prefix', default='tsa')
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    a.per_worker = (a.num + a.workers - 1) // a.workers
    t0 = time.time()
    if a.workers == 1:
        n = _worker((0, a))
    else:
        with mp.get_context('spawn').Pool(a.workers) as pool:
            n = sum(pool.map(_worker, [(w, a) for w in range(a.workers)]))
    # merge shards
    rows = []
    for fn in sorted(os.listdir(a.out)):
        if fn.startswith('manifest.w'):
            with open(os.path.join(a.out, fn), encoding='utf-8') as f:
                rows += [json.loads(l) for l in f if l.strip()]
    with open(os.path.join(a.out, 'manifest.jsonl'), 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    hours = sum(r['duration'] for r in rows) / 3600
    print(f'done: {n} utts, {len(rows)} renders, {hours:.2f} h, {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
