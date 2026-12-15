"""Build short OmniVoice cloning prompts from VoxPopuli (CC0).

Usage: python scripts/build_omni_prompts.py --langs cs,pl,fr --per-lang 60 --seed 42

Finish ranking the current shard before applying gender quotas. Resume
from OUT/prompts.jsonl, skipping complete languages before any downloads.
"""
import argparse
import io
import json
import math
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr


API = 'https://huggingface.co/api/datasets/facebook/voxpopuli/parquet'
DEFAULT_LANGS = 'cs,sk,pl,hu,ro,de,nl,fr,it,es,en_accented'


def shard_urls(lang, splits, limit):
    for split in splits:
        if lang == 'en_accented' and split != 'test':
            continue
        with urlopen(f'{API}/{lang}/{split}', timeout=60) as response:
            urls = json.load(response)
        yield from urls[:limit]


def download(url, path):
    with urlopen(url, timeout=120) as response, path.open('wb') as f:
        shutil.copyfileobj(response, f)


def screen_audio(audio):
    """Return trimmed mono samples, source rate and frame SNR for passing clips."""
    if not audio:
        return None
    if audio.get('bytes'):
        try:
            y, sr = sf.read(io.BytesIO(audio['bytes']), dtype='float32')
        except sf.LibsndfileError:
            return None
    elif audio.get('array') is not None:
        y = np.asarray(audio['array'], dtype=np.float32)
        sr = int(audio.get('sampling_rate') or 16000)
    else:
        return None
    if y.ndim != 1 or not 3 * sr <= len(y) <= 10 * sr:
        return None
    peak = float(np.max(np.abs(y)))
    if not 0 < peak < 0.99:
        return None

    size = round(0.025 * sr)
    frames = y[:len(y) // size * size].reshape(-1, size)
    db = 10 * np.log10(np.maximum(np.mean(frames ** 2, axis=1), 1e-12))
    low, high = np.percentile(db, [10, 90])
    active = np.flatnonzero(db > low + 10)
    if high - low < 15 or len(active) < 0.6 * len(db):
        return None
    margin = round(0.15 * sr)
    y = y[max(0, active[0] * size - margin):(active[-1] + 1) * size + margin]
    if len(y) < 3 * sr:
        return None
    return y, sr, float(high - low)


def score(row):
    return row['snr'] + (2.0 if 5 <= row['dur'] <= 8 else 0.0)


def select_shard(path, lang, best):
    """Update speaker -> (manifest row, samples, rate) in small read batches."""
    columns = ['speaker_id', 'gender', 'normalized_text', 'audio']
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=32, columns=columns):
            for item in batch.to_pylist():
                speaker = str(item['speaker_id']).strip()
                text = item['normalized_text'] or ''
                if speaker in ('', 'None') or '/' in speaker or '\\' in speaker or len(text.split()) < 6:
                    continue
                clip = screen_audio(item['audio'])
                if clip is None:
                    continue
                y, sr, snr = clip
                row = dict(lang=lang, speaker=speaker, gender=item['gender'],
                           wav=f'{lang}/{lang}_{speaker}.wav', text=text, dur=len(y) / sr, snr=snr)
                if speaker not in best or score(row) > score(best[speaker][0]):
                    best[speaker] = (row, y, sr)


def balanced(best, count, seed):
    """Reserve places for each gender, then fill by score with seeded ties."""
    ranked = list(best.values())
    random.Random(seed).shuffle(ranked)
    ranked.sort(key=lambda clip: score(clip[0]), reverse=True)
    quota = min(math.ceil(0.35 * count), count // 2)
    chosen = {}
    for gender in ('female', 'male'):
        group = [clip for clip in ranked if clip[0]['gender'] == gender]
        for clip in group[:quota]:
            chosen[clip[0]['speaker']] = clip
    for clip in ranked:
        if len(chosen) >= count:
            break
        chosen[clip[0]['speaker']] = clip
    return list(chosen.values())


def write_prompts(out, clips, sr, other_rows):
    """Replace the manifest after writing the new WAVs."""
    rows = list(other_rows)
    for row, y, source_sr in clips:
        if y is not None:
            path = out / row['wav']
            path.parent.mkdir(parents=True, exist_ok=True)
            samples = soxr.resample(y, source_sr, sr)
            samples *= 0.9 / np.max(np.abs(samples))
            sf.write(path, samples, sr, subtype='PCM_16')
            row['dur'] = len(samples) / sr
        rows.append(row)
    tmp = out / 'prompts.jsonl.tmp'
    with tmp.open('w', encoding='utf-8') as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
    tmp.replace(out / 'prompts.jsonl')


def build_language(out, lang, urls, per_lang, sr, seed, fetch=download):
    """Consume URLs lazily, reusing any partial selection for this language."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / 'prompts.jsonl'
    rows = []
    if manifest.exists():
        with manifest.open(encoding='utf-8') as f:
            rows = [json.loads(line) for line in f if line.strip()]
    best = {r['speaker']: (r, None, None) for r in rows if r['lang'] == lang}
    if len(best) >= per_lang:
        return [clip[0] for clip in best.values()], 'skipped'

    for url in urls:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'shard.parquet'
            fetch(url, path)
            select_shard(path, lang, best)
        print(f'{lang}: {len(best)} speakers after {url}', flush=True)
        if len(best) >= per_lang:
            break
    clips = balanced(best, per_lang, seed)
    write_prompts(out, clips, sr, (r for r in rows if r['lang'] != lang))
    return [clip[0] for clip in clips], 'written'


def main(argv=None):
    ap = argparse.ArgumentParser(description='Build VoxPopuli reference prompts for OmniVoice.')
    ap.add_argument('--langs', default=DEFAULT_LANGS)
    ap.add_argument('--per-lang', type=int, default=60)
    ap.add_argument('--splits', default='validation,test,train')
    ap.add_argument('--max-shards-per-split', type=int, default=2)
    ap.add_argument('--out', type=Path, default=Path('./omni_prompts'))
    ap.add_argument('--sr', type=int, default=24000)
    ap.add_argument('--seed', type=int, default=42, help='Break equal-score ties reproducibly')
    args = ap.parse_args(argv)
    if min(args.per_lang, args.max_shards_per_split, args.sr) < 1:
        ap.error('speaker count, shard limit and sample rate must be positive')
    langs = [s.strip() for s in args.langs.split(',')]
    splits = [s.strip() for s in args.splits.split(',')]
    if not all(lang.isidentifier() for lang in langs) or not set(splits) <= {'train', 'validation', 'test'}:
        ap.error('expected comma-separated language codes and train, validation or test splits')
    summary = []
    for lang in langs:
        urls = shard_urls(lang, splits, args.max_shards_per_split)
        rows, status = build_language(args.out, lang, urls, args.per_lang, args.sr, args.seed)
        counts = Counter(r['gender'] for r in rows)
        summary.append(f"{lang}: {len(rows)}/{args.per_lang} {status}, female={counts['female']}, "
                       f"male={counts['male']}, other={len(rows) - counts['female'] - counts['male']}")
    print('Summary', *summary, sep='\n')


if __name__ == '__main__':
    main()
