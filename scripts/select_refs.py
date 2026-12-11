"""v5.1 voice prompts: for every VoxPopuli FR speaker, pick the segment that sounds most like radio work
(fast, flat pitch, few pauses, dry and clean), then cut a 7-10 s window of dense speech from it.

Chatterbox copies part of the prompt's delivery (rate, pitch movement), so a parliament speech read with
oratory intonation gives oratory ATC. v5.0 took one segment per speaker without looking at delivery.

usage: select_refs.py OUT_DIR
writes OUT_DIR/vox2_<speaker>_<g>.wav (16 kHz) and OUT_DIR/refs2.csv"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../tsa")))
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import sys, io, os, csv, json
import numpy as np, soundfile as sf, pyarrow.parquet as pq
import paths as P
import audit_audio as A

OUT = sys.argv[1]
PARQUET = sys.argv[2] if len(sys.argv) > 2 else P.VOX_PARQUET
os.makedirs(OUT, exist_ok=True)
t = pq.read_table(PARQUET)
meta = t.select(['speaker_id', 'gender', 'normalized_text']).to_pylist()
idx = [i for i, m in enumerate(meta) if m['speaker_id'] not in (None, 'None') and len(m['normalized_text'].split()) >= 12]
ipas = A.phonemes([meta[i]['normalized_text'] for i in idx], 'fr')
audio = t.column('audio')
rows = []
for i, ipa in zip(idx, ipas):
    a = audio[i].as_py()
    y, sr = sf.read(io.BytesIO(a['bytes']), dtype='float32')
    y = A.load(y, sr)
    if not 5 <= len(y) / 16000 <= 25:
        continue
    r = A.audit_one(y, meta[i]['normalized_text'], 'fr', True, ipa=ipa)
    if r is None or r['f0_sd'] != r['f0_sd']:
        continue
    r.update(i=i, spk=meta[i]['speaker_id'], gender=meta[i]['gender'])
    rows.append(r)
print('segments', len(rows), flush=True)


def z(k):
    v = np.array([r[k] for r in rows], float)
    v = np.where(np.isfinite(v), v, np.nanmedian(v))
    return (v - v.mean()) / (v.std() + 1e-9)


# radio-likeness: fast articulation, flat pitch, few pauses, dry, quiet floor
score = 1.0 * z('art_rate') + 0.6 * z('syl_rate') - 1.0 * z('f0_sd') - 0.5 * z('f0_rng') - 0.6 * z('pause_frac') \
        - 0.4 * z('t20') - 0.4 * z('floor_db')
for r, s in zip(rows, score):
    r['score'] = float(s)
best = {}
for r in rows:
    if r['spk'] not in best or r['score'] > best[r['spk']]['score']:
        best[r['spk']] = r
print('speakers', len(best), flush=True)

from speechmos import dnsmos
out = []
for spk, r in sorted(best.items(), key=lambda kv: -kv[1]['score']):
    a = audio[r['i']].as_py()
    y, sr = sf.read(io.BytesIO(a['bytes']), dtype='float32')
    y = A.load(y, sr)
    # densest 8 s window (least non-speech), starting on a speech onset
    e = A.frames_db(y)
    s, _ = A.speech_mask(e, True)
    W = 800
    if len(s) <= W:
        a0 = int(np.argmax(s))
        seg = y[max(0, a0 * 160 - 800):]
    else:
        dens = np.convolve(s.astype(float), np.ones(W), 'valid')
        cand = [k for k in range(len(dens)) if s[k] and (k == 0 or not s[k - 1])] or [int(np.argmax(dens))]
        a0 = max(cand, key=lambda k: dens[k])
        seg = y[max(0, a0 * 160 - 800): a0 * 160 + W * 160]
    seg = seg * (0.5 / (np.abs(seg).max() + 1e-9))
    q = dnsmos.run(np.clip(seg, -1, 1), sr=16000)
    r.update(sig=float(q['sig_mos']), bak=float(q['bak_mos']), ovrl=float(q['ovrl_mos']), seg_dur=len(seg) / 16000)
    g = 'f' if r['gender'] == 'female' else 'm'
    name = f'vox2_{spk}_{g}.wav'
    sf.write(f'{OUT}/{name}', seg, 16000, subtype='PCM_16')
    r['file'] = name
    out.append(r)
keys = ['file', 'spk', 'gender', 'score', 'syl_rate', 'art_rate', 'f0_sd', 'f0_rng', 'f0_med', 'pause_frac', 't20', 'floor_db', 'sig', 'bak',
        'ovrl', 'seg_dur', 'text']
with open(f'{OUT}/refs2.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, keys, extrasaction='ignore')
    w.writeheader()
    for r in out:
        w.writerow(r)
print(json.dumps(A.summarize(out)), flush=True)
