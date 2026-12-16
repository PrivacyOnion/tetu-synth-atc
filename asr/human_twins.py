"""Human / TTS twin pairs for the human-vs-TTS adversary (train_nemotron.py --adv-human).

Goal: TTS = HUMAN in the encoder. The ASR model reaches 3 % WER on held-out TTS but 20 % on real radio: it leans on
features that only synthetic speech has. A gradient-reversal adversary can remove them, but only if the two classes
differ in nothing else: real clips must not be another language or another topic, or the adversary learns language or
topic and the reversal erases useful information. So both classes say the SAME sentences:
  pool   real English speech from VoxPopuli (CC0; native 'en' and non-native 'en_accented' speakers), with its
         normalized transcript;
  twins  the same transcripts synthesized by Kokoro (random blended voices, optional L1 accent), one twin per clip.
The transcripts are only used to synthesize the twins, never as ASR labels: twins and human clips carry no ASR loss.

usage:
  python asr/human_twins.py pool  --out synth/human --num 6000
  python asr/human_twins.py twins --pool synth/human --out synth/twins
  python asr/human_twins.py pool  --out synth/refs --langs cs,sk,pl,de --per-lang 600 --num 2400   # kNN-VC targets
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _d in (_ROOT, os.path.join(_ROOT, 'tsa'), os.path.join(_ROOT, 'scripts'), _HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np

SR = 16000


def read_rows(path):
    rows = []
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    return rows


def keep_text(text, min_words=4, max_words=40):
    """Transcripts usable for a twin: enough words, letters only (digits would be read differently by the TTS);
    sentence punctuation is allowed and kept for the TTS prosody."""
    words = re.sub(r'[.,?!;:]', ' ', text or '').split()
    return min_words <= len(words) <= max_words and all(w.replace("'", '').replace('-', '').isalpha() for w in words)


def pool(a):
    import pyarrow.parquet as pq
    import soundfile as sf
    import soxr
    from build_omni_prompts import download, screen_audio, shard_urls

    out = Path(a.out)
    (out / 'audio').mkdir(parents=True, exist_ok=True)
    man = out / 'manifest.jsonl'
    rows = read_rows(man)
    done = {r['uid'] for r in rows}
    per_spk, per_lang = {}, {}
    for r in rows:
        per_spk[r['speaker']] = per_spk.get(r['speaker'], 0) + 1
        per_lang[r['lang']] = per_lang.get(r['lang'], 0) + 1
    n = len(rows)
    print(f'resume: {n} clips', flush=True)
    with open(man, 'a', encoding='utf-8') as fo:
        for lang in a.langs.split(','):
            splits = ['test'] if lang == 'en_accented' else a.splits.split(',')
            for url in shard_urls(lang, splits, a.max_shards):
                if n >= a.num or (a.per_lang and per_lang.get(lang, 0) >= a.per_lang):
                    break
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / 'shard.parquet'
                    try:
                        download(url, path)
                    except Exception as e:
                        print('download failed:', repr(e)[:120], flush=True)
                        continue
                    cols = ['audio_id', 'speaker_id', 'gender', 'normalized_text', 'audio']
                    with pq.ParquetFile(path) as pf:
                        have = [c for c in cols if c in pf.schema_arrow.names]
                        for batch in pf.iter_batches(batch_size=32, columns=have):
                            for item in batch.to_pylist():
                                if n >= a.num or (a.per_lang and per_lang.get(lang, 0) >= a.per_lang):
                                    break
                                spk = str(item.get('speaker_id') or '').strip()
                                text = (item.get('normalized_text') or '').strip()
                                if not spk or spk == 'None' or not keep_text(text) or per_spk.get(spk, 0) >= a.per_speaker:
                                    continue
                                uid = f"hum_{lang}_{item.get('audio_id') or hashlib.sha1(f'{spk}|{text}'.encode()).hexdigest()[:12]}"
                                uid = ''.join(c if c.isalnum() or c in '_-' else '_' for c in uid)
                                if uid in done:
                                    continue
                                clip = screen_audio(item['audio'])
                                if clip is None:
                                    continue
                                y, sr, snr = clip
                                if sr != SR:
                                    y = soxr.resample(y, sr, SR)
                                y = np.asarray(y, np.float32)
                                fn = (out / 'audio' / f'{uid}.flac').as_posix()
                                sf.write(fn, y, SR, subtype='PCM_16')
                                dur = round(len(y) / SR, 3)
                                fo.write(json.dumps({'uid': uid, 'audio_filepath': fn, 'clean': fn, 'always_fly': True,
                                                     'duration': dur, 'wav': fn, 'dur': dur, 'vp_text': text, 'lang': lang,
                                                     'speaker': spk, 'gender': item.get('gender'), 'snr': round(snr, 1),
                                                     'human': True}) + '\n')
                                done.add(uid)
                                per_spk[spk] = per_spk.get(spk, 0) + 1
                                per_lang[lang] = per_lang.get(lang, 0) + 1
                                n += 1
                fo.flush()
                print(f'{lang}: {n}/{a.num} clips, {len(per_spk)} speakers', flush=True)
    print('done', n, flush=True)


def twins(a):
    import soundfile as sf
    import soxr
    from kokoro_synth import FOREIGN, FOREIGN_L1, pick_voice, synthesize, trim

    src = read_rows(os.path.join(a.pool, 'manifest.jsonl'))
    out = Path(a.out)
    (out / 'audio').mkdir(parents=True, exist_ok=True)
    man = out / 'manifest.jsonl'
    done = {r.get('twin_of') for r in read_rows(man)}
    todo = [r for r in src if r['uid'] not in done][:max(0, a.num - len(done))] if a.num else [r for r in src if r['uid'] not in done]
    print(f'{len(done)} twins done, {len(todo)} to go', flush=True)
    if a.dry_run:
        synth_fn = None
    else:
        import torch
        from kokoro import KPipeline
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        if dev == 'cuda' and a.gpu_mem_frac > 0:
            torch.cuda.set_per_process_memory_fraction(a.gpu_mem_frac)
        pipes = {k: KPipeline(lang_code=k, repo_id='hexgrad/Kokoro-82M', device=dev) for k in ('a', 'b')}
        vcache = {}

        def voice(name):
            if name not in vcache:
                vcache[name] = pipes['a'].load_voice(name)
            return vcache[name]

        def synth_fn(text, rng):
            lang, v1, v2, w = pick_voice(rng, a.p_foreign)
            l1 = FOREIGN_L1.get(v2[0]) if (v2 in FOREIGN and rng.random() < a.p_accent) else None
            strength = rng.uniform(0.4, 1.0) if l1 else 0.0
            vt = voice(v1) * w + voice(v2) * (1 - w)
            sp = rng.uniform(0.95, 1.2)
            chunks = [np.asarray(r.audio, np.float32).reshape(-1)
                      for r in synthesize(pipes[lang], text, vt, sp, l1, strength, rng) if r.audio is not None]
            if not chunks:
                return None, None
            y = soxr.resample(np.concatenate(chunks), 24000, SR).astype(np.float32)
            return trim(y), dict(voice=f'{v1}+{v2}:{w}', accent=l1, speed=round(sp, 3))

    t0, k = time.time(), 0
    with open(man, 'a', encoding='utf-8') as fo:
        for r in todo:
            rng = random.Random(f'twin-{r["uid"]}')
            text = r['vp_text'].strip().rstrip('.,;:')
            text = text[:1].upper() + text[1:] + ('' if text.endswith(('?', '!')) else '.')
            try:
                if synth_fn is None:      # dry run: a buzz as long as the human clip
                    n = int(r['duration'] * SR)
                    t = np.arange(n) / SR
                    y, info = (0.3 * np.sign(np.sin(2 * np.pi * 140 * t)) * np.hanning(n)).astype(np.float32), {'voice': 'dry'}
                else:
                    y, info = synth_fn(text, rng)
            except Exception as e:
                print('item failed:', repr(e)[:160], flush=True)
                continue
            if y is None or not 0.5 * SR <= len(y) <= 25 * SR or not np.isfinite(y).all():
                continue
            y = (y / (np.abs(y).max() + 1e-9) * 0.9).astype(np.float32)
            uid = 'tw_' + r['uid']
            fn = (out / 'audio' / f'{uid}.flac').as_posix()
            sf.write(fn, y, SR, subtype='PCM_16')
            fo.write(json.dumps(dict(uid=uid, audio_filepath=fn, clean=fn, always_fly=True, duration=round(len(y) / SR, 3),
                                     vp_text=r['vp_text'], twin_of=r['uid'], human=False, engine='kokoro', **info)) + '\n')
            k += 1
            if k % 100 == 0:
                fo.flush()
                print(f'{k}/{len(todo)} twins | {(time.time() - t0) / 60:.1f} min', flush=True)
    print('done', k, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pool', help='download real English VoxPopuli clips (CC0) with transcripts')
    p.add_argument('--out', required=True)
    p.add_argument('--num', type=int, default=6000)
    p.add_argument('--langs', default='en_accented,en')
    p.add_argument('--splits', default='train')
    p.add_argument('--max-shards', type=int, default=6)
    p.add_argument('--per-speaker', type=int, default=12, help='cap per speaker (more speakers, less of each)')
    p.add_argument('--per-lang', type=int, default=0, help='cap per language (0 = none); rows also serve as kNN-VC\n'
                   'reference sets (knnvc_convert.py --prompts reads wav/lang/speaker/dur)')
    t = sub.add_parser('twins', help='Kokoro twin of every pool clip (same transcript)')
    t.add_argument('--pool', required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--num', type=int, default=0, help='0 = one twin per pool clip')
    t.add_argument('--p-foreign', type=float, default=0.6)
    t.add_argument('--p-accent', type=float, default=0.5)
    t.add_argument('--gpu-mem-frac', type=float, default=0.0)
    t.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    {'pool': pool, 'twins': twins}[a.cmd](a)


if __name__ == '__main__':
    main()
