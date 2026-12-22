"""Noisy-student pseudo-labelling of REAL, unlabelled ATC audio (the only place real audio enters training).

Everything else in this repo trains on synthetic speech only. This script turns a pool of real recordings into
training rows labelled by a teacher model, and is the documented exception: evaluation corpora (ATCO2 / UWB-ATCC
test / ATCOSIM test) are never pooled, and the UWB-ATCC train clips used for checkpoint selection (dev) are excluded.

Teacher = ASR checkpoint + RNN-T beam search with the TSA phraseology LM (asr/lm_decode.py). Every clip is decoded
three times: (A) widest right context (lookahead 13 = 1.12 s) + LM -> the label; (B) lookahead 6 + LM; (C) lookahead 13
greedy without LM. A clip is kept when the label is stable across the passes (WER(B,A), WER(C,A) small), has a
plausible speaking rate, and shows no decoding loop. The kept rows carry their confidence features so the trainer or a
later round can re-threshold.

Pools:
  manifest:PATH      JSONL with audio_filepath (from asr/faa_corpus.py; relative paths are relative to the manifest)
  uwb_train          UWB-ATCC train audio, labels ignored, dev subsets removed (CC BY-NC-SA 4.0). Not used for the general
                     model, whose rule is that UWB and ATCO2 stay radios it has never heard.

The teacher must not have been trained on ATCO2 or UWB either: its labels would carry the test corpora into training.

usage:
  python asr/pseudo_label.py --teacher runs/base/best --lm lm/tsa5.pkl --pool manifest:faa/manifest.jsonl --out pl/faa_r1
"""
import argparse
import io
import json
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _d in (_ROOT, os.path.join(_ROOT, 'tsa'), _HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import soundfile as sf

SR = 16000
UWB_FILES = ['data/train-00000-of-00002-4a9602acfde9f517.parquet']   # + every other train shard found in the repo
DEV_EXCLUDE = [(300, 11), (400, 11), (800, 11), (300, 42), (1500, 11)]   # (n, seed) dev subsets ever used


def _wer(ref, hyp):
    from tsa import metrics4 as M4
    r, h = ref.split(), hyp.split()
    if not r:
        return 0.0 if not h else 1.0
    return M4.wer_counts(r, h)[0] / len(r)


def looped(text, n=3, reps=3):
    """Decoder loop: the same n-gram repeated >= reps times in a row ('two two two two two two')."""
    w = text.split()
    for k in range(1, n + 1):
        for i in range(0, max(0, len(w) - k * reps + 1)):
            if all(w[i:i + k] == w[i + j * k:i + (j + 1) * k] for j in range(1, reps)) and \
                    not all(x in ('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine') for x in w[i:i + k]):
                return True
    return False


# FAA tapes: spoken certificates of the re-recordings, and talk about the accidents rather than traffic
EXCLUDE = r'\\b(certify|certified|re ?recording|recorded transmissions|support specialist|september|coordinated universal|automated terminal|' \
          r'hijack\\w*|trade center|unconscious|scramble\\w*|four seven bravo alpha)\\b'


def usable(r, max_b, max_c, exclude=EXCLUDE):
    """Keep a label that is stable over the three passes, plausible in rate, not looping, and about routine traffic."""
    return bool(r['text']) and not r['loop'] and r['wer_b'] <= max_b and r['wer_c'] <= max_c and 0.7 <= r['wps'] <= 7.5 \
        and not (exclude and re.search(exclude, r['text']))


def load_uwb_pool(out_audio):
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(f for f in HfApi().list_repo_files('Jzuluaga/uwb_atcc', repo_type='dataset')
                   if re.match(r'data/train-.*\.parquet$', f))
    dev0 = pd.read_parquet(hf_hub_download('Jzuluaga/uwb_atcc', UWB_FILES[0], repo_type='dataset'), columns=['id'])
    excl = set()
    for n, seed in DEV_EXCLUDE:                       # the exact pandas samples train_nemotron / autopsy scripts used
        excl |= set(dev0.sample(min(n, len(dev0)), random_state=seed)['id'].astype(str))
    os.makedirs(out_audio, exist_ok=True)
    items = []
    for f in files:
        df = pd.read_parquet(hf_hub_download('Jzuluaga/uwb_atcc', f, repo_type='dataset'))
        for _, row in df.iterrows():
            cid = str(row['id'])
            if cid in excl:
                continue
            y, sr = sf.read(io.BytesIO(row['audio']['bytes']), dtype='float32')
            if sr != SR:
                import soxr
                y = soxr.resample(y, sr, SR).astype(np.float32)
            if not (0.6 <= len(y) / SR <= 25):
                continue
            fn = os.path.join(out_audio, f'uwb_{cid}.flac')
            if not os.path.exists(fn):
                sf.write(fn, y, SR, subtype='PCM_16')
            items.append({'id': f'uwb_{cid}', 'audio_filepath': fn, 'source': 'uwb_atcc_train',
                          'license': 'CC BY-NC-SA 4.0 (UWB-ATCC, University of West Bohemia)'})
    print(f'uwb pool: {len(items)} clips ({len(excl)} dev ids excluded)', flush=True)
    return items


def load_manifest_pool(path):
    items = []
    with open(path, encoding='utf-8') as f:
        for l in f:
            if l.strip():
                r = json.loads(l)
                if 0.6 <= r.get('duration', 1.0) <= 25:
                    if not os.path.isabs(r['audio_filepath']):
                        r['audio_filepath'] = os.path.join(os.path.dirname(os.path.abspath(path)), r['audio_filepath'])
                    r.setdefault('id', os.path.splitext(os.path.basename(r['audio_filepath']))[0])
                    items.append(r)
    print(f'manifest pool {path}: {len(items)} clips', flush=True)
    return items


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--teacher', required=True)
    ap.add_argument('--lm', required=True)
    ap.add_argument('--pool', required=True, help="'uwb_train' or 'manifest:PATH'")
    ap.add_argument('--out', required=True)
    ap.add_argument('--lm-weight', type=float, default=0.1)
    ap.add_argument('--len-bonus', type=float, default=0.5)
    ap.add_argument('--beam', type=int, default=4)
    ap.add_argument('--max-sym', type=int, default=4)
    ap.add_argument('--chunk', type=int, default=512, help='clips per encode/decode chunk (bounded memory)')
    ap.add_argument('--max-wer-b', type=float, default=0.2, help='max WER(lookahead-6 pass, label)')
    ap.add_argument('--max-wer-c', type=float, default=0.3, help='max WER(greedy no-LM pass, label)')
    ap.add_argument('--exclude', default=EXCLUDE, help='regular expression: labels that match are dropped')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(argv)

    import sentencepiece as spm

    import eval_asr as E
    import lm_decode as L
    from atc_norm import norm

    os.makedirs(a.out, exist_ok=True)
    items = load_uwb_pool(os.path.join(a.out, 'audio')) if a.pool == 'uwb_train' else load_manifest_pool(a.pool.split(':', 1)[1])
    if a.limit:
        items = items[:a.limit]
    model, processor = E.load_model(a.teacher)
    sp = spm.SentencePieceProcessor(model_file=os.path.join(a.teacher, 'tokenizer.model'))
    lm = L.load_lm(a.lm)
    dec_lm = dict(lm=lm, lm_weight=a.lm_weight, len_bonus=a.len_bonus, beam=a.beam, max_sym=a.max_sym)

    all_path = os.path.join(a.out, 'all.jsonl')
    done = set()
    if os.path.exists(all_path):
        with open(all_path, encoding='utf-8') as f:
            done = {json.loads(l)['id'] for l in f if l.strip()}
    todo = [it for it in items if it['id'] not in done]
    print(f'{len(todo)} clips to label ({len(done)} already done)', flush=True)
    fo = open(all_path, 'a', encoding='utf-8')
    for c0 in range(0, len(todo), a.chunk):
        chunk = todo[c0:c0 + a.chunk]
        wavs = [sf.read(it['audio_filepath'], dtype='float32')[0] for it in chunk]
        enc13 = L.encode(model, processor, wavs, 13)
        hA = L.run_decode(model, sp, enc13, **dec_lm)
        hC = L.run_decode(model, sp, enc13, beam=1, max_sym=a.max_sym)
        del enc13
        enc6 = L.encode(model, processor, wavs, 6)
        hB = L.run_decode(model, sp, enc6, **dec_lm)
        del enc6
        for it, y, ta, tb, tc in zip(chunk, wavs, hA, hB, hC):
            ta, tb, tc = norm(ta), norm(tb), norm(tc)
            dur = len(y) / SR
            r = dict(it, duration=round(dur, 3), text=ta, pl_b=tb, pl_c=tc,
                     wer_b=round(_wer(ta, tb), 3), wer_c=round(_wer(ta, tc), 3),
                     wps=round(len(ta.split()) / max(dur, 0.1), 2), loop=looped(ta), engine='pseudo',
                     teacher=os.path.basename(os.path.dirname(a.teacher.rstrip('/'))))
            fo.write(json.dumps(r) + '\n')
        fo.flush()
        print(f'labelled {c0 + len(chunk)}/{len(todo)}', flush=True)
    fo.close()

    # filter -> manifest the trainer reads (rows without 'clean': real audio, no simulated radio on top)
    rows = [json.loads(l) for l in open(all_path, encoding='utf-8') if l.strip()]
    keep = [r for r in rows if usable(r, a.max_wer_b, a.max_wer_c, a.exclude)]
    with open(os.path.join(a.out, 'manifest.jsonl'), 'w', encoding='utf-8') as f:
        for r in keep:
            f.write(json.dumps(r) + '\n')
    hrs = sum(r['duration'] for r in keep) / 3600
    print(f'kept {len(keep)}/{len(rows)} clips ({hrs:.1f} h) -> {a.out}/manifest.jsonl', flush=True)


if __name__ == '__main__':
    main()
