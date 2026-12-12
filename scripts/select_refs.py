"""Radio-like French voice prompt selector (multi-shard VoxPopuli FR support + incremental CSV merge).

For every unique VoxPopuli FR speaker across one or more Parquet shards, picks the segment that sounds most like
radio work (fast, flat pitch, few pauses, dry and clean), then extracts the densest 8-second speech window.

usage: select_refs.py OUT_DIR [--merge-csv EXISTING.csv] [PARQUET1 PARQUET2 ...]
writes OUT_DIR/vox2_<speaker>_<g>.wav (16 kHz) and OUT_DIR/refs2.csv"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../tsa")))
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import argparse, csv, io, json, os, sys
import paths as P

KEYS = ['file', 'spk', 'gender', 'score', 'syl_rate', 'art_rate', 'f0_sd', 'f0_rng', 'f0_med', 'pause_frac', 't20',
        'floor_db', 'sig', 'bak', 'ovrl', 'seg_dur', 'text']


def passes_radio_filter(r):
    """Return True if a speaker row satisfies all radio-like prosody, reverb, and DNSMOS quality thresholds."""
    try:
        t20_raw = r.get('t20', '')
        t20 = float(t20_raw) if str(t20_raw).strip() not in ('', 'nan', 'None') else 999.0
        seg_dur_raw = r.get('seg_dur', 5.0)
        seg_dur = float(seg_dur_raw) if str(seg_dur_raw).strip() not in ('', 'nan', 'None') else 5.0
        return (
            float(r['f0_sd']) <= 3.2
            and 5.0 <= float(r['art_rate']) <= 9.0
            and float(r['sig']) >= 3.3
            and float(r['bak']) >= 3.5
            and float(r['pause_frac']) <= 0.22
            and t20 <= 85.0
            and seg_dur >= 4.5
        )
    except (KeyError, TypeError, ValueError):
        return False


def _rank_row(r):
    return (passes_radio_filter(r), float(r['score']))


def merge_catalogs(existing_rows, new_rows):
    """Merge speaker catalogs keeping the best entry per unique speaker_id.

    Entries passing the radio-like DNSMOS/prosody filter always outrank failing entries
    so a fast-but-noisy segment never displaces a clean passing prompt for the same speaker.
    """
    best = {}
    for r in list(existing_rows) + list(new_rows):
        spk = str(r['spk'])
        if spk not in best or _rank_row(r) > _rank_row(best[spk]):
            best[spk] = r
    return sorted(best.values(), key=lambda r: -float(r['score']))


def main(argv=None):
    ap = argparse.ArgumentParser(description='Select radio-like French voice prompts from VoxPopuli FR Parquet shards.')
    ap.add_argument('out_dir', help='Output directory for 16 kHz WAV prompts and refs2.csv')
    ap.add_argument('parquets', nargs='*', help='One or more VoxPopuli FR Parquet files (defaults to $TSA_VOX_PARQUET)')
    ap.add_argument('--merge-csv', help='Optional existing refs2.csv to merge & deduplicate by speaker_id')
    ap.add_argument('--no-wav', action='store_true', help='Write refs2.csv metadata only (skip writing WAV files)')
    args = ap.parse_args(argv)

    out_dir = args.out_dir
    parquets = args.parquets or [P.VOX_PARQUET]
    os.makedirs(out_dir, exist_ok=True)

    # Fail fast if required heavy deps (soundfile/pyarrow/speechmos/onnxruntime) are unavailable before processing shards
    import numpy as np, soundfile as sf, pyarrow.parquet as pq
    import audit_audio as A
    from speechmos import dnsmos

    rows = []
    for p_idx, pq_path in enumerate(parquets):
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
            r.update(pq_path=pq_path, i=i, spk=str(meta[i]['speaker_id']), gender=meta[i]['gender'], text=meta[i]['normalized_text'])
            rows.append(r)
            n_shard += 1
        print(f'shard {p_idx + 1}/{len(parquets)} ({os.path.basename(pq_path)}): {n_shard} segments', flush=True)
    print('total segments', len(rows), flush=True)

    prev_rows = []
    prev_ranks = {}
    if args.merge_csv and os.path.exists(args.merge_csv):
        with open(args.merge_csv, encoding='utf-8') as f:
            prev_rows = list(csv.DictReader(f))
        for pr in prev_rows:
            spk_id = str(pr['spk'])
            rk = _rank_row(pr)
            if spk_id not in prev_ranks or rk > prev_ranks[spk_id]:
                prev_ranks[spk_id] = rk

    out = []
    if rows:
        def z(k):
            v = np.array([r[k] for r in rows], float)
            fin = v[np.isfinite(v)]
            fill = float(np.median(fin)) if len(fin) else 0.0
            v = np.where(np.isfinite(v), v, fill)
            return (v - v.mean()) / (v.std() + 1e-9)

        score = 1.0 * z('art_rate') + 0.6 * z('syl_rate') - 1.0 * z('f0_sd') - 0.5 * z('f0_rng') - 0.6 * z('pause_frac') \
                - 0.4 * z('t20') - 0.4 * z('floor_db')
        for r, s in zip(rows, score):
            r['score'] = float(s)

        best = {}
        for r in rows:
            if r['spk'] not in best or r['score'] > best[r['spk']]['score']:
                best[r['spk']] = r
        print('unique speakers in batch', len(best), flush=True)

        by_pq = {}
        for spk, r in best.items():
            by_pq.setdefault(r['pq_path'], []).append((spk, r))

        for pq_path, items in by_pq.items():
            audio = pq.read_table(pq_path, columns=['audio']).column('audio')
            for spk, r in items:
                a = audio[r['i']].as_py()
                y, sr = sf.read(io.BytesIO(a['bytes']), dtype='float32')
                y = A.load(y, sr)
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
                wav_out = os.path.join(out_dir, name)
                if not args.no_wav and (spk not in prev_ranks or _rank_row(r) > prev_ranks[spk] or not os.path.exists(wav_out)):
                    sf.write(wav_out, seg, 16000, subtype='PCM_16')
                r['file'] = name
                out.append(r)

    if prev_rows:
        out = merge_catalogs(prev_rows, out)
    else:
        out.sort(key=lambda r: -float(r['score']))

    csv_path = os.path.join(out_dir, 'refs2.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, KEYS, extrasaction='ignore')
        w.writeheader()
        for r in out:
            w.writerow(r)

    pool = [r for r in out if passes_radio_filter(r)]
    n_f = sum(r['gender'] == 'female' for r in pool)
    n_m = len(pool) - n_f
    print(f'screened radio-like pool: {len(pool)}/{len(out)} speakers (female={n_f}, male={n_m})', flush=True)


if __name__ == '__main__':
    main()
