"""Production bilingual (EN/FR) ATC dataset generator for Tetu Synth ATC (TSA).

Features:
- Deterministic, strictly speaker-disjoint train/val splits (zero speaker overlap).
- Balanced across radio channel styles (atco2, uwb) and roles (atco, pilot).
- Resumable execution via JSONL manifests (--resume).
- Strict French PER quality gate (--per-max 0.15, up to --max-attempts 3 within the same split).
- Optional Parquet export (--export-parquet) ready for Hugging Face datasets / wav2vec2 training.
- Fast --dry-run mode to validate split balance, zero speaker leakage, and manifests without TTS weights.

Examples:
  # Validate a 200-utterance speaker-disjoint bilingual plan (offline, no TTS weights)
  python scripts/generate_dataset.py --out output/demo --num-en 100 --num-fr 100 --dry-run

  # Generate a production bilingual dataset and export Parquet shards
  python scripts/generate_dataset.py --out output/tsa_v1 --num-en 2000 --num-fr 2000 --resume --export-parquet
"""
import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_TSA = os.path.join(_ROOT, 'tsa')
for _d in (_TSA, _ROOT):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from tsa import atc_text as T
from tsa import fr_gen as F
from tsa import paths as P


DEFAULT_FR_RECIPE = {
    'exag': [0.3, 0.4],
    'cfg': [0.45, 0.55],
    'temp': 0.7,
    'fast': 1.2,
    'p_fast': 0.3,
    'cfg_fast': [0.55, 0.65],
    'p_female': 0.35,
}


def load_en_speakers(speakers_file=None, wer_max=0.12, sig_min=3.0):
    """Return sorted list of screened EN speaker identifiers ('model::sid')."""
    path = speakers_file or P.SPEAKERS_FILE
    if not os.path.exists(path):
        return []
    data = P.read_json(path)
    out = []
    for model, spks in sorted(data.items()):
        if 'fr_FR' in model:
            continue
        for sid, info in sorted(spks.items(), key=lambda kv: int(kv[0])):
            if info.get('wer', 1.0) <= wer_max and info.get('sig', 0.0) >= sig_min:
                out.append(f'{model}::{sid}')
    return out


def load_fr_prompts(csv_path=None):
    """Return radio-like screened VoxPopuli FR prompt dicts."""
    path = csv_path
    if path is None:
        cand = os.path.join(P.VOX_REFS2_DIR, 'refs2.csv')
        path = cand if os.path.exists(cand) else P.VOX_REFS2_CSV
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    pool = [
        r for r in rows
        if float(r['f0_sd']) <= 3.2
        and float(r['art_rate']) >= 5.0
        and float(r['sig']) >= 3.3
        and float(r['bak']) >= 3.5
        and float(r['pause_frac']) <= 0.22
    ]
    return pool


def split_speakers(speakers, val_ratio, seed):
    """Deterministically partition unique speaker IDs into disjoint (train, val) lists."""
    uniq = sorted(set(speakers))
    if not uniq:
        return [], []
    rng = random.Random(seed)
    rng.shuffle(uniq)
    if val_ratio <= 0.0 or len(uniq) < 2:
        return uniq, []
    n_val = max(1, int(round(len(uniq) * val_ratio)))
    n_val = min(n_val, len(uniq) - 1)
    return sorted(uniq[n_val:]), sorted(uniq[:n_val])


def verify_speaker_disjoint(records):
    """Assert that train and val splits share zero speakers per language."""
    by_split = {'train': set(), 'val': set()}
    for r in records:
        sp = r.get('split')
        spk = r.get('speaker_id')
        if sp in by_split and spk:
            by_split[sp].add((r['lang'], spk))
    overlap = by_split['train'] & by_split['val']
    if overlap:
        raise AssertionError(f'Speaker leakage detected between train and val: {sorted(overlap)[:5]}')
    return len(by_split['train']), len(by_split['val'])


def build_plan(num_en, num_fr, styles, style_weights=None, val_ratio=0.1, seed=2026, speakers_file=None, fr_csv=None):
    """Create a deterministic, speaker-disjoint, style- & role-balanced utterance plan."""
    en_spks = load_en_speakers(speakers_file)
    fr_pool = load_fr_prompts(fr_csv)
    en_train, en_val = split_speakers(en_spks, val_ratio, seed + 11)

    fr_by_spk = {}
    for row in fr_pool:
        spk = row.get('spk') or row['file'].replace('.wav', '')
        fr_by_spk.setdefault(spk, []).append(row)
    fr_train_spks, fr_val_spks = split_speakers(list(fr_by_spk.keys()), val_ratio, seed + 29)

    rng = random.Random(seed)
    weights = style_weights if style_weights and len(style_weights) == len(styles) else [1.0] * len(styles)

    def _pick_style(idx):
        if style_weights is None:
            return styles[idx % len(styles)]
        return rng.choices(styles, weights=weights, k=1)[0]

    records = []

    # ---- English plan
    n_en_val = int(round(num_en * val_ratio)) if en_val else 0
    en_splits = ['val'] * n_en_val + ['train'] * (num_en - n_en_val)
    rng.shuffle(en_splits)
    en_seed = seed * 1000
    en_count = 0
    while en_count < num_en:
        text, segs, meta = T.sample(T.Gen(f'tsa-en-{en_seed}'))
        en_seed += 1
        if meta['lang'] != 'en':
            continue
        sp = en_splits[en_count]
        spk_pool = en_val if sp == 'val' else en_train
        spk_id = spk_pool[en_count % len(spk_pool)] if spk_pool else f'en_{sp}_{en_count}'
        style = _pick_style(en_count)
        records.append({
            'id': f'en_{en_count + 1:06d}',
            'split': sp,
            'lang': 'en',
            'style': style,
            'role': meta['role'],
            'scenario': meta['scenario'],
            'kind': meta['kind'],
            'cs_home': meta.get('cs_home', 'eu'),
            'seed': en_seed - 1,
            'speaker_id': spk_id,
            'text': text,
            'tts_segments': segs,
        })
        en_count += 1

    # ---- French plan (honors p_female gender ratio while remaining strictly speaker-disjoint per split)
    p_female = float(DEFAULT_FR_RECIPE.get('p_female', 0.35))
    n_fr_val = int(round(num_fr * val_ratio)) if fr_val_spks else 0
    fr_splits = ['val'] * n_fr_val + ['train'] * (num_fr - n_fr_val)
    rng.shuffle(fr_splits)
    fr_by_gender = {
        sp: {
            'female': [s for s in pool if fr_by_spk[s][0].get('gender') == 'female'],
            'male': [s for s in pool if fr_by_spk[s][0].get('gender') != 'female'],
        }
        for sp, pool in (('train', fr_train_spks), ('val', fr_val_spks))
    }
    fr_g_idx = {('train', 'female'): 0, ('train', 'male'): 0, ('val', 'female'): 0, ('val', 'male'): 0}
    for i in range(num_fr):
        s_seed = seed * 1000 + 500_000 + i
        s = F.sample(s_seed)
        sp = fr_splits[i]
        spk_pool = fr_val_spks if sp == 'val' else fr_train_spks
        if spk_pool:
            want_g = 'female' if rng.random() < p_female else 'male'
            g_pool = fr_by_gender[sp][want_g] or spk_pool
            gi = fr_g_idx[(sp, want_g)]
            spk_id = g_pool[gi % len(g_pool)]
            fr_g_idx[(sp, want_g)] = gi + 1
        else:
            spk_id = f'fr_{sp}_{i}'
        ref_file = fr_by_spk[spk_id][0]['file'] if spk_id in fr_by_spk else ''
        style = _pick_style(i)
        records.append({
            'id': f'fr_{i + 1:06d}',
            'split': sp,
            'lang': 'fr',
            'style': style,
            'role': s['role'],
            'scenario': s['scenario'],
            'kind': s['kind'],
            'seed': s_seed,
            'speaker_id': spk_id,
            'ref_file': ref_file,
            'text': s['text'],
            'tts': s['tts'],
        })

    verify_speaker_disjoint(records)
    return {
        'records': records,
        'en_pools': {'train': en_train, 'val': en_val},
        'fr_pools': {'train': fr_train_spks, 'val': fr_val_spks},
        'fr_by_spk': fr_by_spk,
    }


def _load_done_ids(manifest_path):
    if not os.path.exists(manifest_path):
        return set()
    done = set()
    with open(manifest_path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                done.add(json.loads(line)['id'])
    return done


def _append_jsonl(path, rec):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')


def _export_parquet(jsonl_path, parquet_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = []
    if os.path.exists(jsonl_path):
        with open(jsonl_path, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    if not rows:
        return 0
    # Avoid empty dicts inside struct columns (PyArrow cannot write zero-field structs to Parquet)
    norm_rows = []
    for r in rows:
        r2 = dict(r)
        if isinstance(r2.get('channel'), dict) and not r2['channel']:
            r2['channel'] = None
        norm_rows.append(r2)
    table = pa.Table.from_pylist(norm_rows)
    pq.write_table(table, parquet_path)
    return len(norm_rows)


def synthesize_en(records, en_pools, out_dir, done_ids, max_attempts=4, save_clean=False):
    import soundfile as sf
    from tsa import gen4 as G

    synth = G.Synth4(P.MODELS_DIR)
    completed = 0
    for rec in records:
        if rec['id'] in done_ids:
            continue
        wav_dir = os.path.join(out_dir, rec['split'], 'wav')
        os.makedirs(wav_dir, exist_ok=True)
        split_pool = en_pools.get(rec['split'], [])
        got = None
        for att in range(max_attempts):
            spk_str = rec['speaker_id'] if att < 2 else (split_pool[(rec['seed'] + att) % len(split_pool)] if split_pool else rec['speaker_id'])
            force_spk = None
            if '::' in spk_str:
                m_name, sid_str = spk_str.rsplit('::', 1)
                force_spk = (m_name, int(sid_str))
            try:
                z, meta, y_clean = synth.synth_utterance(
                    rec['tts_segments'], rec, rec['seed'] + att * 10_000_000, style=rec['style'],
                    force_speaker=force_spk, want_clean=True,
                )
                got = (z, meta, y_clean, spk_str)
                break
            except RuntimeError as e:
                if att + 1 == max_attempts:
                    print(f"WARN EN {rec['id']} failed after {max_attempts} attempts: {e}", flush=True)
        if got is None:
            continue
        z, meta, y_clean, req_spk = got
        wav_rel = os.path.join(rec['split'], 'wav', f"{rec['id']}.wav").replace('\\', '/')
        sf.write(os.path.join(out_dir, wav_rel), z, 16000, subtype='PCM_16')
        if save_clean:
            clean_dir = os.path.join(out_dir, rec['split'], 'clean')
            os.makedirs(clean_dir, exist_ok=True)
            sf.write(os.path.join(clean_dir, f"{rec['id']}.wav"), y_clean, 16000, subtype='PCM_16')
        actual_spk = f"{meta['tts'].get('model', meta['tts']['voice'])}::{meta['tts']['speaker']}"
        if '::' in req_spk and actual_spk != req_spk:
            raise AssertionError(f"Speaker mismatch for {rec['id']}: requested {req_spk}, got {actual_spk}")
        out_rec = {
            'id': rec['id'],
            'split': rec['split'],
            'lang': 'en',
            'style': rec['style'],
            'role': meta['role'],
            'scenario': meta['scenario'],
            'speaker_id': actual_spk,
            'audio_path': wav_rel,
            'duration_s': round(len(z) / 16000.0, 3),
            'text': meta['text'],
            'channel': meta.get('channel', {}),
        }
        _append_jsonl(os.path.join(out_dir, f"{rec['split']}.jsonl"), out_rec)
        completed += 1
    return completed


def synthesize_fr(records, fr_pools, fr_by_spk, out_dir, done_ids, per_max=0.15, max_attempts=3, recipe=None, save_clean=False):
    import numpy as np
    import soundfile as sf
    import soxr
    from tsa import audit_audio as A
    from tsa import fr_post as FP
    from tsa import fr_quality as Q
    from tsa import radio4 as R4
    from tsa import tstretch as TS

    rc = dict(DEFAULT_FR_RECIPE, **(recipe or {}))
    fast_mul = float(rc.get('fast', 1.0))
    p_fast = float(rc.get('p_fast', 0.0)) if fast_mul != 1.0 else 0.0
    fast_dir = os.path.join(P.VOX_REFS2_FAST_DIR, f'x{fast_mul:.2f}') if p_fast > 0 else None
    if fast_dir:
        os.makedirs(fast_dir, exist_ok=True)
    cand_dir = os.path.join(out_dir, '_fr_cand')
    os.makedirs(cand_dir, exist_ok=True)
    pending = [r for r in records if r['id'] not in done_ids]
    if not pending:
        return 0

    syl_map = {it['id']: A.n_syll(ipa) for it, ipa in zip(pending, A.phonemes([it['tts'] for it in pending], 'fr'))}
    best = {}
    tried_spks = {it['id']: set() for it in pending}

    for attempt in range(max_attempts):
        todo = [it for it in pending if it['id'] not in best or not best[it['id']]['ok']]
        if not todo:
            break
        jobs = []
        attempt_meta = {}
        for it in todo:
            rng = np.random.default_rng([it['seed'], 2, attempt])
            split_pool = fr_pools[it['split']]
            if not split_pool:
                raise RuntimeError(f"No French speakers available for split '{it['split']}'; run scripts/select_refs.py first.")
            cands = [s for s in split_pool if s not in tried_spks[it['id']]] or split_pool
            spk = it['speaker_id'] if (attempt == 0 and it['speaker_id'] in cands) else cands[int(rng.integers(0, len(cands)))]
            tried_spks[it['id']].add(spk)
            ref_row = fr_by_spk[spk][0]
            ref_wav = os.path.join(P.VOX_REFS2_DIR, ref_row['file'])
            if not os.path.exists(ref_wav):
                raise FileNotFoundError(
                    f"Missing French prompt WAV '{ref_wav}'. Extract prompts with: python scripts/select_refs.py vox_refs2 <parquet>"
                )
            use_fast = bool(fast_dir and rng.random() < p_fast)
            if use_fast:
                fp_fast = os.path.join(fast_dir, ref_row['file'])
                if not os.path.exists(fp_fast):
                    y_ref, sr_ref = sf.read(ref_wav, dtype='float32')
                    z_ref = TS.stretch(y_ref, fast_mul, 'atempo', sr_ref)
                    sf.write(fp_fast, z_ref / (np.abs(z_ref).max() + 1e-9) * 0.5, sr_ref, subtype='PCM_16')
                ref_wav = fp_fast
            ex = float(rng.uniform(*rc['exag']))
            cfg = float(rng.uniform(*(rc['cfg_fast'] if use_fast else rc['cfg'])))
            cid = f"{it['id']}_a{attempt}"
            jobs.append({
                'id': cid,
                'tts': it['tts'],
                'ref': ref_wav,
                'exaggeration': ex,
                'cfg': cfg,
                'temperature': rc['temp'],
                'seed': it['seed'] * 10 + attempt,
            })
            attempt_meta[it['id']] = {'cid': cid, 'spk': spk, 'ref': ref_row['file'], 'attempt': attempt + 1}

        jobs_path = os.path.join(cand_dir, f'jobs_a{attempt}.jsonl')
        with open(jobs_path, 'w', encoding='utf-8') as f:
            for j in jobs:
                f.write(json.dumps(j, ensure_ascii=False) + '\n')

        log_path = os.path.join(cand_dir, f'cb_a{attempt}.log')
        with open(log_path, 'w', encoding='utf-8') as log_f:
            subprocess.run(
                [P.CB_PYTHON, os.path.join(P.SCRIPTS_DIR, 'cb_batch.py'), jobs_path, cand_dir],
                check=True,
                env={**os.environ, 'CB_THREADS': os.environ.get('CB_THREADS', '2')},
                stdout=log_f,
                stderr=subprocess.STDOUT,
            )

        for it in todo:
            am = attempt_meta[it['id']]
            wav_fp = os.path.join(cand_dir, f"{am['cid']}.wav")
            if not os.path.exists(wav_fp):
                continue
            y24, sr = sf.read(wav_fp, dtype='float32')
            rng_p = np.random.default_rng([it['seed'], 9, attempt])
            y = soxr.resample(y24, sr, 16000).astype(np.float32)
            cut = FP.truncated(y)
            y = FP.trim(y, rng_p)
            y, _, n_breath = FP.regap(y, rng_p)
            e = A.frames_db(y)
            s_mask, _ = A.speech_mask(e, True)
            sp_idx = np.where(s_mask)[0]
            span = (sp_idx[-1] + 1 - sp_idx[0]) * 0.01 if len(sp_idx) > 5 else len(y) / 16000.0
            rate0 = syl_map[it['id']] / max(span, 0.1)
            target = float(np.clip(rng_p.normal(5.3 if it['role'] == 'atco' else 5.1, 0.5), 4.3, 6.3))
            tempo = float(np.clip(target / rate0, 1.0, 1.3))
            y = FP.tempo(y, tempo)
            hyp = Q.asr(y)
            per = round(Q.per(it['tts'], hyp), 4)
            ok = (per <= per_max) and (not cut)
            cand = {'y': y, 'per': per, 'cut': cut, 'ok': ok, 'breaths': n_breath, 'tempo': round(tempo, 3), **am}
            prev = best.get(it['id'])
            if prev is None or (cand['cut'], cand['per']) < (prev['cut'], prev['per']):
                best[it['id']] = cand

    chans = {st: R4.Channel(style=st) for st in ('atco2', 'uwb', 'wild')}
    written = 0
    for it in pending:
        cand = best.get(it['id'])
        if cand is None or not cand['ok']:
            continue
        wav_dir = os.path.join(out_dir, it['split'], 'wav')
        os.makedirs(wav_dir, exist_ok=True)
        y = cand['y']
        rng_c = np.random.default_rng([it['seed'], 5])
        z, cinfo = chans[it['style']](R4._shelf(y, 2000, -2.5, True).astype(np.float32), rng_c, role=it['role'])
        wav_rel = os.path.join(it['split'], 'wav', f"{it['id']}.wav").replace('\\', '/')
        sf.write(os.path.join(out_dir, wav_rel), z, 16000, subtype='PCM_16')
        if save_clean:
            clean_dir = os.path.join(out_dir, it['split'], 'clean')
            os.makedirs(clean_dir, exist_ok=True)
            sf.write(os.path.join(clean_dir, f"{it['id']}.wav"), y, 16000, subtype='PCM_16')
        out_rec = {
            'id': it['id'],
            'split': it['split'],
            'lang': 'fr',
            'style': it['style'],
            'role': it['role'],
            'scenario': it['scenario'],
            'speaker_id': cand['spk'],
            'audio_path': wav_rel,
            'duration_s': round(len(z) / 16000.0, 3),
            'text': it['text'],
            'tts_text': it['tts'],
            'per': cand['per'],
            'attempts': cand['attempt'],
            'channel': cinfo,
        }
        _append_jsonl(os.path.join(out_dir, f"{it['split']}.jsonl"), out_rec)
        written += 1
    return written


def parse_args(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--config')
    pre_args, _ = pre.parse_known_args(argv)

    ap = argparse.ArgumentParser(description='Generate a speaker-disjoint bilingual ATC dataset with TSA.')
    ap.add_argument('--config', help='Optional JSON config file (CLI flags override config values)')
    ap.add_argument('--out', default=P.OUT_DIR, help='Output dataset directory')
    ap.add_argument('--num-en', type=int, default=100, help='Number of English utterances')
    ap.add_argument('--num-fr', type=int, default=100, help='Number of French utterances')
    ap.add_argument('--styles', default='atco2,uwb,wild', help='Comma-separated radio channel styles (atco2,uwb,wild)')
    ap.add_argument('--style-weights', default=None, help='Optional comma-separated weights matching --styles (default 0.4,0.4,0.2 for atco2,uwb,wild)')
    ap.add_argument('--val-ratio', type=float, default=0.1, help='Fraction of speakers/utterances reserved for val')
    ap.add_argument('--seed', type=int, default=2026, help='Master deterministic seed (>= 0)')
    ap.add_argument('--per-max', type=float, default=0.15, help='Strict max French phoneme error rate')
    ap.add_argument('--max-attempts', type=int, default=3, help='Max French TTS attempts per utterance')
    ap.add_argument('--resume', action='store_true', help='Skip IDs already present in train.jsonl / val.jsonl')
    ap.add_argument('--save-clean', action='store_true', help='Also save pre-radio clean WAVs')
    ap.add_argument('--export-parquet', action='store_true', help='Export train.parquet & val.parquet via pyarrow')
    ap.add_argument('--dry-run', action='store_true', help='Write speaker-disjoint plan and manifests without TTS')
    if pre_args.config:
        cfg = P.read_json(pre_args.config)
        defaults = {}
        for k, v in cfg.items():
            attr = k.replace('-', '_')
            if isinstance(v, list) and attr in ('styles', 'style_weights'):
                v = ','.join(str(x) for x in v)
            defaults[attr] = v
        ap.set_defaults(**defaults)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.seed < 0:
        raise ValueError(f'--seed must be >= 0, got {args.seed}')
    styles = [s.strip() for s in args.styles.split(',') if s.strip()]
    if not styles:
        raise ValueError('At least one radio channel style must be specified via --styles')
    for st in styles:
        if st not in ('atco2', 'uwb', 'wild'):
            raise ValueError(f'Unsupported style: {st}')
    style_weights = None
    if args.style_weights is not None:
        parsed_w = [float(x.strip()) for x in str(args.style_weights).split(',') if x.strip()]
        if len(parsed_w) != len(styles):
            raise ValueError(f'--style-weights length ({len(parsed_w)}) must match --styles length ({len(styles)})')
        if any(w < 0 for w in parsed_w) or sum(parsed_w) <= 0:
            raise ValueError(f'Invalid --style-weights (must be non-negative with positive sum): {parsed_w}')
        style_weights = parsed_w
    elif styles == ['atco2', 'uwb', 'wild']:
        style_weights = [0.4, 0.4, 0.2]

    os.makedirs(args.out, exist_ok=True)
    plan = build_plan(args.num_en, args.num_fr, styles, style_weights=style_weights, val_ratio=args.val_ratio, seed=args.seed)
    records = plan['records']
    n_train_spks, n_val_spks = verify_speaker_disjoint(records)
    P.write_json(os.path.join(args.out, 'plan.json'), records, ensure_ascii=False, indent=1)

    done_ids = set()
    if args.resume:
        done_ids |= _load_done_ids(os.path.join(args.out, 'train.jsonl'))
        done_ids |= _load_done_ids(os.path.join(args.out, 'val.jsonl'))
    else:
        for sp in ('train', 'val'):
            mp = os.path.join(args.out, f'{sp}.jsonl')
            if os.path.exists(mp):
                os.remove(mp)
        shutil.rmtree(os.path.join(args.out, '_fr_cand'), ignore_errors=True)

    if args.dry_run:
        written = 0
        for rec in records:
            if rec['id'] in done_ids:
                continue
            _append_jsonl(os.path.join(args.out, f"{rec['split']}.jsonl"), rec)
            written += 1
        summary = {
            'mode': 'dry-run',
            'total_planned': len(records),
            'written': written,
            'train_records': sum(r['split'] == 'train' for r in records),
            'val_records': sum(r['split'] == 'val' for r in records),
            'train_unique_speakers': n_train_spks,
            'val_unique_speakers': n_val_spks,
            'speaker_overlap': 0,
            'styles': styles,
        }
    else:
        en_recs = [r for r in records if r['lang'] == 'en']
        fr_recs = [r for r in records if r['lang'] == 'fr']
        n_en = synthesize_en(en_recs, plan['en_pools'], args.out, done_ids, save_clean=args.save_clean) if en_recs else 0
        n_fr = synthesize_fr(
            fr_recs, plan['fr_pools'], plan['fr_by_spk'], args.out, done_ids,
            per_max=args.per_max, max_attempts=args.max_attempts, save_clean=args.save_clean,
        ) if fr_recs else 0
        summary = {
            'mode': 'synthesize',
            'total_planned': len(records),
            'written_en': n_en,
            'written_fr': n_fr,
            'train_unique_speakers': n_train_spks,
            'val_unique_speakers': n_val_spks,
            'speaker_overlap': 0,
            'per_max': args.per_max,
        }

    if args.export_parquet:
        pq_counts = {}
        for sp in ('train', 'val'):
            pq_counts[sp] = _export_parquet(
                os.path.join(args.out, f'{sp}.jsonl'),
                os.path.join(args.out, f'{sp}.parquet'),
            )
        summary['parquet_rows'] = pq_counts

    P.write_json(os.path.join(args.out, 'stats.json'), summary, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))
    return summary


if __name__ == '__main__':
    main()
