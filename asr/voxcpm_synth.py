"""Fifth neural TTS engine: VoxCPM2 (OpenBMB, Apache-2.0, 2 B params, 30 languages) driven by TSA phraseology.

Why another engine: the model reaches ~3 % WER on held-out synthetic speech but ~20 % on real radio, and the gap is
mostly the voices. Each engine has its own vocoder fingerprint and prosody; more engines and more speakers make the
encoder ignore them. VoxCPM2 adds three voice sources:
  - clone        : a VoxPopuli CC0 prompt (cs, sk, pl, hu, de, ...) speaking its own language + English ATC text;
                   the English keeps that speaker's timbre and L1 colouring (reference-audio cloning).
  - clone_style  : the same, with a style instruction in parentheses ("(fast and clipped)", "(tense, hurried)").
  - design       : no reference; a natural-language voice description ("(A middle-aged man with a strong Czech
                   accent, speaking fast)") creates a new speaker.
Only clean 16 kHz FLAC is written (`always_fly=True`): the trainer applies a fresh radio channel every epoch.

Install on the GPU VM: `pip install voxcpm` (Python >= 3.10, torch >= 2.5, CUDA >= 12). If it conflicts with the
host transformers used by the Nemotron QC, install it in a venv and pass `--qc-python "$(command -v python3)"`.
Untested on GPU when written (2026-12-16): run a smoke test first (`--num 32`) and listen to a few files.

usage:
  python asr/voxcpm_synth.py --out /content/synth/voxA --num 20000 --prompts /content/prompts2 --seed 1
  python asr/voxcpm_synth.py --out /tmp/vx --num 8 --prompts prompts --dry-run       # pipeline test, no model
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _d in (_ROOT, os.path.join(_ROOT, 'tsa'), _HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np

from cosyvoice_synth import build_manifest_row, load_done_uids, load_pools, pick_prompt, postprocess_audio
from kokoro_synth import tts_text

DEFAULT_MODEL = 'openbmb/VoxCPM2'
MODE_W = {'clone': 0.0, 'clone_style': 0.6, 'design': 0.4}   # plain clone: every output rejected in the T4 smoke test, see log
STYLES = ['slightly faster', 'fast and clipped', 'calm and steady', 'tense, hurried', 'flat and tired',
          'loud and clear', 'quiet, a little mumbled', 'busy, speaking quickly', 'relaxed, routine tone']
# Accents heard on central-European ATC frequencies, weighted toward the UWB/ATCO2 airspace.
ACCENTS = {'Czech': 4.0, 'Slovak': 2.0, 'Polish': 1.5, 'Hungarian': 1.2, 'German': 1.5, 'Austrian': 1.0,
           'Swiss German': 0.8, 'Dutch': 0.6, 'French': 1.0, 'Italian': 0.8, 'Spanish': 0.8, 'Romanian': 0.6,
           'Russian': 0.6, 'Greek': 0.4, 'Turkish': 0.4, 'Scandinavian': 0.4, 'British': 0.6, 'American': 0.4}
AGES = ['young', 'middle-aged', 'older']


def pick_mode(rng, weights=MODE_W):
    modes = [m for m, w in weights.items() if w > 0]
    return rng.choices(modes, weights=[weights[m] for m in modes])[0]


def design_description(rng, role):
    """Natural-language voice description for VoxCPM2 voice design; returns (description, accent, gender)."""
    gender = 'woman' if rng.random() < (0.3 if role == 'pilot' else 0.35) else 'man'
    accent = rng.choices(list(ACCENTS), weights=list(ACCENTS.values()))[0]
    strength = rng.choice(['a slight', 'a noticeable', 'a strong'])
    age = rng.choice(AGES)
    desc = f"{'An' if age[0] in 'aeiou' else 'A'} {age} {gender} with {strength} {accent} accent, {rng.choice(STYLES)}"
    return desc, accent, gender


def instructed_text(tts, mode, rng, role):
    """Text actually sent to VoxCPM2: '(description)text' for design, '(style)text' for clone_style."""
    if mode == 'design':
        desc, accent, gender = design_description(rng, role)
        return f'({desc}){tts}', accent, gender
    if mode == 'clone_style':
        return f'({rng.choice(STYLES)}){tts}', None, None
    return tts, None, None


class FakeVoxCPM:
    """Stand-in for --dry-run: a voiced-like buzz whose length follows the text (tests the whole pipeline)."""
    class _M:
        sample_rate = 48000
    tts_model = _M()

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def generate(self, text, reference_wav_path=None, cfg_value=2.0, inference_timesteps=10):
        n = int(48000 * (0.4 + 0.06 * len(text.split(')')[-1])))
        t = np.arange(n) / 48000
        return (0.3 * np.sign(np.sin(2 * np.pi * 130 * t)) * np.hanning(n)
                + 0.01 * self.rng.standard_normal(n)).astype(np.float32)


def load_model(name, dry_run=False, seed=0):
    if dry_run:
        return FakeVoxCPM(seed)
    from voxcpm import VoxCPM
    return VoxCPM.from_pretrained(name, load_denoiser=False)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Synthesize ATC English with VoxCPM2 (clone, styled clone, voice design).')
    ap.add_argument('--out', required=True)
    ap.add_argument('--num', type=int, default=1000)
    ap.add_argument('--prompts', required=True, help='dir with prompts.jsonl (VoxPopuli CC0 speaker prompts)')
    ap.add_argument('--seed', type=int, default=1, help='RNG seed (also shards manifest.<seed>.jsonl)')
    ap.add_argument('--prefix', default='vox')
    ap.add_argument('--model', default=DEFAULT_MODEL)
    ap.add_argument('--modes', default='clone:0,clone_style:0.6,design:0.4')
    ap.add_argument('--steps', type=int, default=10, help='diffusion inference timesteps')
    ap.add_argument('--qc-model', default='nvidia/nemotron-3.5-asr-streaming-0.6b', help="'' disables inline QC")
    ap.add_argument('--qc-python', default='', help='other interpreter for the QC worker (separate venv)')
    ap.add_argument('--qc-batch', type=int, default=32)
    ap.add_argument('--dry-run', action='store_true', help='no model: synthetic buzz, for pipeline tests')
    a = ap.parse_args(argv)
    a.mode_w = {k: float(v) for k, v in (x.split(':') for x in a.modes.split(','))}
    if a.dry_run:          # never let fake audio count as finished work in a real manifest
        a.prefix = f'dry{a.prefix}'
    if set(a.mode_w) - set(MODE_W):
        ap.error(f'--modes keys must be in {sorted(MODE_W)}')
    return a


def main(argv=None):
    a = parse_args(argv)
    os.makedirs(os.path.join(a.out, 'audio'), exist_ok=True)
    man_path = os.path.join(a.out, f'manifest.{a.seed}.jsonl')
    stem = f'{a.prefix}{a.seed}_'
    done = load_done_uids(man_path)
    n_ok = sum(u.startswith(stem) for u in done)
    if n_ok >= a.num:
        print('done', n_ok, flush=True)
        return
    pools = load_pools(a.prompts)
    import soundfile as sf
    import soxr
    from tsa import atc_text as T

    model = load_model(a.model, a.dry_run, a.seed)
    sr_in = int(model.tts_model.sample_rate)
    qc_proc = qc_inproc = None
    if a.qc_model and not a.dry_run:
        if a.qc_python:
            qc_proc = subprocess.Popen([a.qc_python, os.path.join(_HERE, 'cosyvoice_synth.py'), '--qc-worker', a.qc_model],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding='utf-8')
        else:
            import eval_asr as E
            qc_inproc = E.load_model(a.qc_model)

    def qc_scores(rows, wavs):
        if qc_proc is not None:
            print(json.dumps(rows), file=qc_proc.stdin, flush=True)
            reply = qc_proc.stdout.readline()
            if not reply:
                raise RuntimeError('QC worker exited; check --qc-python / --qc-model')
            return json.loads(reply)
        if qc_inproc is None:
            return [None] * len(rows)
        import eval_asr as E
        from atc_norm import norm
        from tsa import metrics4 as M4
        hyps = E.transcribe(qc_inproc[0], qc_inproc[1], wavs, 13, 'en-US', len(wavs))
        return [round(M4.wer_counts(norm(r['text']).split(), norm(h).split())[0] / max(1, len(norm(r['text']).split())), 3)
                for r, h in zip(rows, hyps)]

    pend, idx, fails, seconds, t0, rejects = [], 0, 0, 0.0, time.monotonic(), {}
    with open(man_path, 'a', encoding='utf-8') as man:
        def flush():
            nonlocal n_ok, seconds
            if not pend:
                return
            rows = []
            for it in pend:
                fn = os.path.join(a.out, 'audio', f'{it["uid"]}.flac')
                sf.write(fn, it['y'], 16000, subtype='PCM_16')
                row = build_manifest_row(audio_filepath=fn, duration=len(it['y']) / 16000, text=it['text'], tts=it['tts'],
                                         role=it['role'], scenario=it['scenario'], uid=it['uid'],
                                         prompt_lang=it['prompt_lang'], prompt_speaker=it['prompt_speaker'],
                                         mode=it['mode'], speed=1.0, prompt_gender=it['gender'])
                row.update(engine='voxcpm', voice=f'voxcpm:{it["mode"]}:{it["prompt_lang"]}:{it["prompt_speaker"]}',
                           accent=it['accent'], instruction=it['instruction'])
                rows.append(row)
            for row, q in zip(rows, qc_scores(rows, [it['y'] for it in pend])):
                row['qc_wer'] = q
                man.write(json.dumps(row) + '\n')
                seconds += row['duration']
                n_ok += 1
            man.flush()
            pend.clear()
            el = max(time.monotonic() - t0, 1e-6)
            print(f'{n_ok}/{a.num} utts | {el / 60:.1f} min | {seconds / el:.2f}x real time', flush=True)

        while n_ok + len(pend) < a.num:
            uid = f'{stem}{idx:07d}'
            idx += 1
            if uid in done:
                continue
            seed_str = f'{a.prefix}-{a.seed}-{idx}'
            rng = random.Random(seed_str)
            text, segs, meta = T.sample(T.Gen(seed_str))
            tts = tts_text(segs)
            if meta['lang'] != 'en' or not text.strip() or not tts:
                continue
            mode = pick_mode(rng, a.mode_w)
            prompt_lang, prompt, _ = pick_prompt(rng, pools)
            full, d_accent, d_gender = instructed_text(tts, mode, rng, meta['role'])
            try:
                kw = dict(text=full, cfg_value=round(rng.uniform(1.6, 2.4), 2), inference_timesteps=a.steps)
                if mode != 'design':
                    kw['reference_wav_path'] = prompt['wav']
                raw = model.generate(**kw)
            except Exception as exc:              # one bad item must not kill the run
                fails += 1
                print('item failed:', repr(exc)[:200], flush=True)
                if fails >= 20:
                    raise RuntimeError('20 consecutive VoxCPM2 failures') from exc
                continue
            y = postprocess_audio(raw, sr_in, 16000, resample_fn=soxr.resample)
            if y is None:                         # empty, too short/long or not finite: counts as a failure
                arr = np.asarray(raw, np.float32).reshape(-1) if raw is not None else np.zeros(0, np.float32)
                rejects[mode] = rejects.get(mode, 0) + 1
                print(f'rejected {mode}: {len(arr) / sr_in:.2f} s raw, peak {float(np.abs(arr).max()) if arr.size else 0:.3f}, '
                      f'finite {bool(np.isfinite(arr).all())} | rejects so far {rejects}', flush=True)
                fails += 1
                if fails >= 50:
                    raise RuntimeError('50 consecutive unusable VoxCPM2 outputs')
                continue
            fails = 0
            pend.append(dict(uid=uid, y=y, text=text, tts=tts, role=meta['role'], scenario=meta.get('scenario'), mode=mode,
                             prompt_lang='design' if mode == 'design' else prompt_lang,
                             prompt_speaker='design' if mode == 'design' else prompt['speaker'],
                             gender=d_gender if mode == 'design' else prompt.get('gender'),
                             accent=d_accent if mode == 'design' else prompt_lang,
                             instruction=full[1:full.index(')')] if full.startswith('(') else None))
            if len(pend) >= a.qc_batch:
                flush()
        flush()
    if qc_proc is not None:
        qc_proc.stdin.close()
        qc_proc.wait(timeout=60)
    print('done', n_ok, flush=True)


if __name__ == '__main__':
    main()
