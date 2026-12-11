"""Radio-like French voice prompt selector (multi-shard VoxPopuli FR support).

For every unique VoxPopuli FR speaker across one or more Parquet shards, picks the segment that sounds most like
radio work (fast, flat pitch, few pauses, dry and clean), then extracts the densest 8-second speech window.

usage: select_refs.py OUT_DIR [PARQUET1 PARQUET2 ...]
writes OUT_DIR/vox2_<speaker>_<g>.wav (16 kHz) and OUT_DIR/refs2.csv"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../tsa")))
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import sys, io, os, csv, json
import numpy as np, soundfile as sf, pyarrow.parquet as pq
import paths as P
import audit_audio as A

OUT = sys.argv[1]
PARQUETS = sys.argv[2:] if len(sys.argv) > 2 else [P.VOX_PARQUET]
os.makedirs(OUT, exist_ok=True)

rows = []
for p_idx, pq_path in enumerate(PARQUETS):
    t = pq.read_table(pq_path)
    meta = t.select(['speaker_id', 'gender', 'normalized_text']).to_pylist()
    idx = [i for i, m in enumerate(meta) if m['speaker_id'] not in (None, 'None') and len(m['normalized_text'].split()) >= 12]
    if not idx:
        continue
    ipas = A.phonemes([meta[i]['normalized_text'] for i in idx], 'fr')
    audio = t.column('audio')
    n_shard = 0
    for i, ipa in zip(idx, ipas):
        a = audio[i].as_py()
        y, sr = sf.read(io.BytesIO(a['bytes']), dtype='float32')
        y = A.load(y, sr)
        if not 5 <= len(y) / 16000 <= 25:
            continue
        r = A.audit_one(y, meta[i]['normalized_text'], 'fr', True, ipa=ipa)
        if r is None or r['f0_sd'] != r['f0_sd']:
            continue
        r.update(pq_path=pq_path, i=i, spk=str(meta[i]['speaker_id']), gender=meta[i]['gender'])
        rows.append(r)
        n_shard += 1
    print(f'shard {p_idx + 1}/{len(PARQUETS)} ({os.path.basename(pq_path)}): {n_shard} segments', flush=True)
print('total segments', len(rows), flush=True)


def z(k):
    v = np.array([r[k] for r in rows], float)
    v = np.where(np.isfinite(v), v, np.nanmedian(v))
    return (v - v.mean()) / (v.std() + 1e-9)


# radio-likeness: fast articulation, flat pitch, few pauses, dry, quiet floor
score = 1.0 * z('art_rate') + 0.6 * z('syl_rate') - 1.0 * z('f0_sd') - 0.5 * z('f0_rng') - 0.6 * z('pause_frac') \
        - 0.4 * z('t20') - 0.4 * z('floor_db')
for r, s in zip(rows, score):
    r['score'] = float(s)

# Deduplicate strictly by speaker_id across all shards (keep highest-scoring segment per speaker)
best = {}
for r in rows:
    if r['spk'] not in best or r['score'] > best[r['spk']]['score']:
        best[r['spk']] = r
print('unique speakers', len(best), flush=True)

from speechmos import dnsmos

# Group winning segments by source parquet so each shard is opened only once for extraction
by_pq = {}
for spk, r in best.items():
    by_pq.setdefault(r['pq_path'], []).append((spk, r))

out = []
for pq_path, items in by_pq.items():
    audio = pq.read_table(pq_path, columns=['audio']).column('audio')
    for spk, r in items:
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
        sf.write(os.path.join(OUT, name), seg, 16000, subtype='PCM_16')
        r['file'] = name
        out.append(r)

out.sort(key=lambda r: -r['score'])
keys = ['file', 'spk', 'gender', 'score', 'syl_rate', 'art_rate', 'f0_sd', 'f0_rng', 'f0_med', 'pause_frac', 't20', 'floor_db', 'sig', 'bak',
        'ovrl', 'seg_dur', 'text']
with open(os.path.join(OUT, 'refs2.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, keys, extrasaction='ignore')
    w.writeheader()
    for r in out:
        w.writerow(r)

pool = [r for r in out if r['f0_sd'] <= 3.2 and r['art_rate'] >= 5.0 and r['sig'] >= 3.3 and r['bak'] >= 3.5 and r['pause_frac'] <= 0.22]
n_f = sum(r['gender'] == 'female' for r in pool)
n_m = len(pool) - n_f
print(f'screened radio-like pool: {len(pool)}/{len(out)} speakers (female={n_f}, male={n_m})', flush=True)
print(json.dumps(A.summarize(out)), flush=True)
