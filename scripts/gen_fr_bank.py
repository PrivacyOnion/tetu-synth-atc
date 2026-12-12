"""Bank of French clean voices made with the production FR voice pipeline (fr_gen + Chatterbox Multilingual +
fr_post + PER gate), used to calibrate radio4 EQ/LTAS for French ATC speech (via scripts/ltas_check.py --lang fr).

Supports optional cross-lingual European L2 French accents (--l2-ref-dir + --l2-ratio) using clean non-French
speaker prompts (e.g. VoxPopuli EN/DE/IT/ES) cloned into French by Chatterbox Multilingual.

Usage:
  python scripts/gen_fr_bank.py --out iter/frbank --n 100
  python scripts/gen_fr_bank.py --out iter/frbank --n 100 --l2-ref-dir data/vox_l2_refs --l2-ratio 0.25
"""
import argparse
import glob
import json
import os
import subprocess
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_TSA = os.path.join(_ROOT, 'tsa')
for _d in (_TSA, _ROOT):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from tsa import fr_gen as F
from tsa import paths as P
from scripts.generate_dataset import DEFAULT_FR_RECIPE, load_fr_prompts


def main(argv=None):
    ap = argparse.ArgumentParser(description='Generate a clean French calibration bank (frbank).')
    ap.add_argument('--out', default=P.iter_dir('frbank'), help='Output directory (writes clean/*.wav + meta.json)')
    ap.add_argument('--n', type=int, default=100, help='Target number of clean French utterances')
    ap.add_argument('--per-max', type=float, default=0.15, help='Max phoneme error rate gate')
    ap.add_argument('--max-attempts', type=int, default=3, help='Max Chatterbox attempts per utterance')
    ap.add_argument('--seed', type=int, default=800000, help='Starting deterministic seed')
    ap.add_argument('--fr-csv', default=None, help='Optional override path to refs2.csv')
    ap.add_argument('--l2-ref-dir', default=None, help='Optional dir of non-FR WAV prompts for L2 French accents')
    ap.add_argument('--l2-ratio', type=float, default=0.0, help='Fraction of prompts drawn from --l2-ref-dir (0.0-1.0)')
    args = ap.parse_args(argv)

    import numpy as np
    import soundfile as sf
    import soxr
    from tsa import audit_audio as A
    from tsa import fr_post as FP
    from tsa import fr_quality as Q

    os.makedirs(os.path.join(args.out, 'clean'), exist_ok=True)
    cand_dir = os.path.join(args.out, '_cand')
    os.makedirs(cand_dir, exist_ok=True)

    fr_pool = load_fr_prompts(args.fr_csv)
    if not fr_pool:
        raise RuntimeError('No screened French prompts found; run scripts/select_refs.py first.')
    l2_wavs = sorted(glob.glob(os.path.join(args.l2_ref_dir, '*.wav'))) if args.l2_ref_dir else []
    if args.l2_ratio > 0 and not l2_wavs:
        raise FileNotFoundError(f'No WAV files found in --l2-ref-dir {args.l2_ref_dir!r}')

    # Sample balanced ATCO / pilot French utterances
    items = []
    roles = {'atco': 0, 'pilot': 0}
    seed = args.seed
    while len(items) < args.n and seed < args.seed + 20 * args.n:
        s = F.sample(seed)
        seed += 1
        if roles[s['role']] >= (args.n + 1) // 2:
            continue
        roles[s['role']] += 1
        items.append({'id': f'frb_{len(items) + 1:03d}', 'seed': seed - 1, **s})

    syl_map = {it['id']: A.n_syll(ipa) for it, ipa in zip(items, A.phonemes([it['tts'] for it in items], 'fr'))}
    rc = dict(DEFAULT_FR_RECIPE)
    best = {}

    for attempt in range(args.max_attempts):
        todo = [it for it in items if it['id'] not in best or not best[it['id']]['ok']]
        if not todo:
            break
        jobs, ameta = [], {}
        for it in todo:
            rng = np.random.default_rng([it['seed'], 3, attempt])
            use_l2 = bool(l2_wavs and rng.random() < args.l2_ratio)
            if use_l2:
                ref_wav = l2_wavs[int(rng.integers(0, len(l2_wavs)))]
                spk = 'l2_' + os.path.splitext(os.path.basename(ref_wav))[0]
                label = 'fr_l2'
            else:
                row = fr_pool[int(rng.integers(0, len(fr_pool)))]
                ref_wav = os.path.join(P.VOX_REFS2_DIR, row['file'])
                if not os.path.exists(ref_wav):
                    raise FileNotFoundError(f"Missing French prompt WAV '{ref_wav}'.")
                spk = row.get('spk') or row['file'].replace('.wav', '')
                label = 'fr_native'
            cid = f"{it['id']}_a{attempt}"
            jobs.append({
                'id': cid,
                'tts': it['tts'],
                'ref': ref_wav,
                'exaggeration': float(rng.uniform(*rc['exag'])),
                'cfg': float(rng.uniform(*rc['cfg'])),
                'temperature': rc['temp'],
                'seed': it['seed'] * 10 + attempt,
            })
            ameta[it['id']] = {'cid': cid, 'spk': spk, 'label': label, 'attempt': attempt + 1}

        jobs_path = os.path.join(cand_dir, f'jobs_a{attempt}.jsonl')
        with open(jobs_path, 'w', encoding='utf-8') as f:
            for j in jobs:
                f.write(json.dumps(j, ensure_ascii=False) + '\n')

        subprocess.run(
            [P.CB_PYTHON, os.path.join(P.SCRIPTS_DIR, 'cb_batch.py'), jobs_path, cand_dir],
            check=True,
            env={**os.environ, 'CB_THREADS': os.environ.get('CB_THREADS', '2')},
        )

        batch = []
        for it in todo:
            am = ameta[it['id']]
            wav_fp = os.path.join(cand_dir, f"{am['cid']}.wav")
            if not os.path.exists(wav_fp):
                continue
            y24, sr = sf.read(wav_fp, dtype='float32')
            rng_p = np.random.default_rng([it['seed'], 9, attempt])
            y = soxr.resample(y24, sr, 16000).astype(np.float32)
            cut = FP.truncated(y)
            y = FP.trim(y, rng_p)
            y, _, _ = FP.regap(y, rng_p)
            e = A.frames_db(y)
            s_mask, _ = A.speech_mask(e, True)
            sp_idx = np.where(s_mask)[0]
            span = (sp_idx[-1] + 1 - sp_idx[0]) * 0.01 if len(sp_idx) > 5 else len(y) / 16000.0
            rate0 = syl_map[it['id']] / max(span, 0.1)
            target = float(np.clip(rng_p.normal(5.3 if it['role'] == 'atco' else 5.1, 0.5), 4.3, 6.3))
            y = FP.tempo(y, float(np.clip(target / rate0, 1.0, 1.3)))
            post_fp = os.path.join(cand_dir, f"{am['cid']}_post.wav")
            sf.write(post_fp, y, 16000, subtype='PCM_16')
            batch.append((it, am, post_fp, y, cut))

        hyps = Q.asr_batch([b[3] for b in batch]) if batch else []
        for (it, am, post_fp, _y, cut), hyp in zip(batch, hyps):
            per = round(Q.per(it['tts'], hyp), 4)
            ok = (per <= args.per_max) and (not cut)
            cand = {'post_fp': post_fp, 'per': per, 'cut': cut, 'ok': ok, **am}
            prev = best.get(it['id'])
            if prev is None or (cand['cut'], cand['per']) < (prev['cut'], prev['per']):
                best[it['id']] = cand

    metas = []
    out_roles = {'atco': 0, 'pilot': 0}
    for k, it in enumerate(items, 1):
        cand = best.get(it['id'])
        if not cand or not cand['ok']:
            continue
        name = f"{len(metas) + 1:03d}_{it['role']}"
        y, _ = sf.read(cand['post_fp'], dtype='float32')
        sf.write(os.path.join(args.out, 'clean', f'{name}.wav'), y, 16000, subtype='PCM_16')
        out_roles[it['role']] += 1
        metas.append({
            'name': name,
            'text': it['text'],
            'tts': it['tts'],
            'role': it['role'],
            'speaker': cand['spk'],
            'label': cand['label'],
            'per': cand['per'],
        })

    P.write_json(os.path.join(args.out, 'meta.json'), metas, indent=1, ensure_ascii=False)
    print(f"@@DONE {len(metas)}/{len(items)} roles={out_roles} out={args.out}")


if __name__ == '__main__':
    main()
