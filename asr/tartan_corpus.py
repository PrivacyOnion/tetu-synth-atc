"""Real tower / CTAF radio of the TartanAviation dataset (CMU AirLab) -> unlabelled training pool for pseudo_label.py.

Source: J. Patrikar et al., "TartanAviation: Image, Speech, and ADS-B Trajectory Datasets for Terminal Airspace Operations"
(arXiv 2403.03372), CC BY 4.0. The authors recorded it with their own receivers, authorised by the two airports: KAGC (Pittsburgh
Allegheny County, 121.1 MHz tower) and KBTP (Butler, 123.05 MHz, pilots talking to each other). The utterances come from
the segmented copy twangodev/tartanaviation-atc-adsb-utterances (531k segments, 16 kHz).

That author also publishes machine transcripts (twangodev/tartanaviation-atc-labels). They are NOT used as training labels:
one of the three models voting is fine-tuned on ATCO2, a test corpus here. Only the few hundred utterances reviewed by a
human are used, as a development radio, and every day that contains one of them is kept out of the training pool.

usage:
  python asr/tartan_corpus.py --out tartan --hours 60        # audio/*.flac + manifest.jsonl (id, airport, date, duration)
"""
import argparse
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

SR = 16000
UTT = 'datasets/twangodev/tartanaviation-atc-adsb-utterances'
LAB = 'datasets/twangodev/tartanaviation-atc-labels'
LICENSE = 'CC BY 4.0 (TartanAviation, CMU AirLab)'
REVIEWED = ('verified', 'edited', 'rejected', 'non_speech')


def held_out_days(meta):
    """(airport, date) pairs that contain a human-reviewed utterance: same voices, weather and traffic as the dev clips."""
    r = meta[meta['review_status'].isin(REVIEWED)]
    return set(zip(r['airport'], r['date'], strict=True))


def select_shards(meta, hours, seed=0, min_sec=1.0, max_sec=20.0, balance=0.5):
    """Rows of whole (shard, row group) blocks drawn at random until `hours`, `balance` = share of the smaller airport (KBTP).

    Whole blocks because the audio is stored that way: a random draw of single rows would download everything."""
    held = held_out_days(meta)
    ok = meta[(meta['duration_s'] >= min_sec) & (meta['duration_s'] <= max_sec)]
    ok = ok[[k not in held for k in zip(ok['airport'], ok['date'], strict=True)]]
    out = []
    for ap, share in (('kbtp', balance), ('kagc', 1 - balance)):
        x = ok[ok['airport'] == ap]
        size = x.groupby(['shard', 'rg'])['duration_s'].sum().sample(frac=1.0, random_state=seed) / 3600
        take = size.index[(size.cumsum() - size) < hours * share]
        out.append(x[x.set_index(['shard', 'rg']).index.isin(take)])
    import pandas as pd
    return pd.concat(out, ignore_index=True)


def load_meta(workers=8, transcripts=False):
    """Everything but the audio (a few MB per shard), with the place of each row in the parquet files."""
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()

    def labels(p):
        with fs.open(p) as f:
            return pq.read_table(f, columns=['utterance_id', 'review_status'] + ['transcript'] * transcripts).to_pandas()

    def rows(p):
        with fs.open(p) as f:
            pf = pq.ParquetFile(f)
            d = pf.read(columns=['utterance_id', 'clip_id', 'airport', 'date', 'duration_s']).to_pandas()
            n = [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)]
        d['shard'], d['rg'], d['pos'] = p, np.repeat(np.arange(len(n)), n), np.concatenate([np.arange(k) for k in n])
        return d

    with ThreadPoolExecutor(workers) as ex:
        lab = pd.concat(ex.map(labels, sorted(fs.glob(LAB + '/shard-*.parquet'))), ignore_index=True)
        met = pd.concat(ex.map(rows, sorted(fs.glob(UTT + '/shard-*.parquet'))), ignore_index=True)
    return met.merge(lab, on='utterance_id', how='left')


def read_audio(g, tries=5):
    """((shard, row group), rows) -> [(row, 16 kHz mono float32)]; a block that cannot be read is dropped with a message."""
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfFileSystem
    (shard, rg), x = g
    for k in range(tries):
        try:
            with HfFileSystem().open(shard) as f:
                col = pq.ParquetFile(f).read_row_group(int(rg), columns=['audio']).column('audio')
            break
        except Exception as e:  # noqa: BLE001 - network
            print(f'retry {shard} {rg}: {e!r}'[:160], flush=True)
            time.sleep(10 * (k + 1))
    else:
        print(f'LOST {shard} {rg}', flush=True)
        return []
    out = []
    for r in x.itertuples(index=False):
        y, sr = sf.read(io.BytesIO(col[int(r.pos)].as_py()['bytes']), dtype='float32')
        if sr == SR:
            out.append((r, y if y.ndim == 1 else y.mean(1)))
    return out


def load_reviewed(workers=6):
    """The utterances whose transcript a human accepted or corrected: [{id, audio, text, airport, date, status}]."""
    m = load_meta(transcripts=True)
    m = m[m['review_status'].isin(['verified', 'edited'])]
    with ThreadPoolExecutor(workers) as ex:
        got = [x for rows in ex.map(read_audio, list(m.groupby(['shard', 'rg']))) for x in rows]
    if len(got) != len(m):
        raise RuntimeError(f'only {len(got)} of {len(m)} reviewed utterances could be read: the dev set must not change between runs')
    return [{'id': 'tartan_' + r.utterance_id.replace('/', '_'), 'audio': y, 'text': r.transcript, 'airport': r.airport,
             'date': r.date, 'status': r.review_status} for r, y in sorted(got, key=lambda t: t[0].utterance_id)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--hours', type=float, default=60.0)
    ap.add_argument('--balance', type=float, default=0.5, help='share of KBTP (pilots only, no tower)')
    ap.add_argument('--min-sec', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args(argv)
    import numpy as np
    import soundfile as sf
    t0 = time.time()
    os.makedirs(os.path.join(a.out, 'audio'), exist_ok=True)
    meta = load_meta()
    sel = select_shards(meta, a.hours, a.seed, a.min_sec, balance=a.balance)
    print(f'{len(meta)} utterances, {len(held_out_days(meta))} days held out, selected {len(sel)} '
          f'({sel["duration_s"].sum() / 3600:.1f} h, {sel["date"].nunique()} days)', flush=True)

    def pull(g):
        out = []
        for r, y in read_audio(g):
            if float(np.abs(y).max(initial=0)) < 1e-3:
                continue
            uid = 'tartan_' + r.utterance_id.replace('/', '_')
            sf.write(os.path.join(a.out, 'audio', uid + '.flac'), y, SR, subtype='PCM_16')
            out.append({'id': uid, 'audio_filepath': f'audio/{uid}.flac', 'duration': round(len(y) / SR, 3), 'airport': r.airport,
                        'date': r.date, 'source': 'tartanaviation', 'license': LICENSE})
        return out

    n = sec = 0
    with open(os.path.join(a.out, 'manifest.jsonl'), 'w', encoding='utf-8') as fo, ThreadPoolExecutor(a.workers) as ex:
        for rows in ex.map(pull, list(sel.groupby(['shard', 'rg']))):
            for r in rows:
                fo.write(json.dumps(r) + '\n')
                n, sec = n + 1, sec + r['duration']
    print(f'{n} utterances, {sec / 3600:.1f} h -> {a.out}/manifest.jsonl in {(time.time() - t0) / 60:.0f} min', flush=True)


if __name__ == '__main__':
    main()
