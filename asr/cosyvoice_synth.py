"""Fourth neural TTS engine: CosyVoice2-0.5B (FunAudioLLM/QwenAudio, Apache-2.0) driven by TSA phraseology.

Why: real European ATC is L1-accented English (Czech controllers, European pilots). CosyVoice2-0.5B is a
Qwen2.5-0.5B speech-token LM + causal flow-matching decoder + HiFT vocoder with two zero-shot cloning modes:
  - cross-lingual (`inference_cross_lingual`): a Czech/Slovak/Polish/German/... VoxPopuli CC0 prompt speaking
    its own language + English ATC text -> English speech carrying that speaker's timbre and L1 colouring.
  - zero-shot (`inference_zero_shot`): an `en_accented` VoxPopuli prompt + its English transcript -> accented
    English cloning with full LLM + flow conditioning.

Each prompt's acoustic/speaker features (CAM++ embedding, 25 Hz speech tokens, 24 kHz mel features) are
extracted and cached ONCE via `add_zero_shot_spk(..., zero_shot_spk_id)` and reused on every utterance.
Speaking rate uses CosyVoice2's native non-streaming `speed` control (mel interpolation before HiFT, skewed
fast to match real ATC ~4.8 words/s). Only CLEAN 16 kHz FLAC is written (`always_fly=True`): the trainer
renders a fresh `tsa.radio4` VHF channel on every epoch.

Verified against upstream QwenAudio/CosyVoice (formerly FunAudioLLM/CosyVoice) commit
`06becc8476ae40d1cb9afe8143e7311e650a301c` (submodule `third_party/Matcha-TTS` at
`dd9105b34bf2be2230f4aa1e4769fb586a3c824e`) and HF weights `FunAudioLLM/CosyVoice2-0.5B`.

Python 3.13 / Colab A100 compatibility & exact install:
  Colab's host env (Python 3.13 + `transformers>=5.13` for Nemotron ASR + `torchaudio>=2.9`) is NOT directly
  compatible with CosyVoice2 for four reasons verified against the upstream source:
    1. `requirements.txt` pins `torch==2.3.1`, `numpy==1.26.4`, `onnxruntime-gpu==1.18.0` (no cp313 wheels).
    2. `cosyvoice/llm/llm.py` (`Qwen2Encoder.forward_one_step`) passes a 1-token mask (`masks[:, -1, :]`) with
       `past_key_values`, which silently masks out generated tokens on `transformers>=4.53` / `5.x` -> loops
       or garbled audio. CosyVoice2 requires `transformers==4.51.3`.
    3. `cosyvoice/utils/file_utils.py` calls `torchaudio.load(wav, backend='soundfile')`, which breaks on
       `torchaudio>=2.9` (torchcodec transition).
    4. `third_party/Matcha-TTS` imports `diffusers.models.lora.LoRACompatibleLinear` (needs `diffusers==0.29.0`),
       and `openai-whisper==20231117` imports `pkg_resources` in `setup.py` (needs `setuptools<81`).

  Workaround (tested pattern: separate Python 3.11 venv via `uv`, kept UNACTIVATED so `--qc-python` runs
  Nemotron ASR QC in the host Colab Python 3.13 / `transformers>=5.13` interpreter):

    # 1. Clone CosyVoice + Matcha-TTS submodule at pinned commit
    git clone --recursive https://github.com/QwenAudio/CosyVoice.git /content/CosyVoice
    git -C /content/CosyVoice checkout 06becc8476ae40d1cb9afe8143e7311e650a301c
    git -C /content/CosyVoice submodule update --init --recursive

    # 2. Isolated Python 3.11 venv via uv (do NOT activate)
    python -m pip install -q uv
    python -m uv venv --seed --python 3.11 /content/cosyvoice
    C=/content/cosyvoice/bin/python
    "$C" -m pip install -q "setuptools<81" wheel
    "$C" -m pip install -q torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
    "$C" -m pip install -q numpy==1.26.4 transformers==4.51.3 "huggingface-hub>=0.30,<1.0" \
      diffusers==0.29.0 conformer==0.3.2 HyperPyYAML==1.2.3 omegaconf==2.3.0 hydra-core==1.3.2 \
      inflect==7.3.1 librosa==0.10.2 lightning==2.2.4 matplotlib==3.7.5 modelscope==1.20.0 \
      onnx==1.16.0 onnxruntime-gpu==1.20.2 protobuf==4.25 pyarrow==18.1.0 pydantic==2.7.0 \
      pyworld==0.3.4 rich==13.7.1 soundfile==0.12.1 soxr einops regex tqdm wetext==0.0.4 \
      x-transformers==2.11.24
    "$C" -m pip install -q --no-build-isolation openai-whisper==20231117
    # Optional if torchaudio/sox complains on Linux: sudo apt-get install -y sox libsox-dev

    # 3. Download CosyVoice2-0.5B weights (HF overseas; ModelScope alternative: iic/CosyVoice2-0.5B)
    "$C" -c "from huggingface_hub import snapshot_download; snapshot_download('FunAudioLLM/CosyVoice2-0.5B', local_dir='/content/CosyVoice/pretrained_models/CosyVoice2-0.5B')"

    # 4. Run from repo root (run several processes with distinct --seed for parallel A100 throughput;
    #    each writes manifest.<seed>.jsonl, read by train_nemotron.py via 'synth/cosyvoice/manifest*.jsonl')
    "$C" asr/cosyvoice_synth.py --out synth/cosyvoice --num 5000 --prompts prompts --seed 1 \
      --cosyvoice-dir /content/CosyVoice --qc-python "$(command -v python)"

Note on precision: CosyVoice2 exposes `fp16=True` (FP16 AMP on Qwen2 LLM + causal Flow; HiFT vocoder stays
FP32 for stability). External `bfloat16` autocast does not propagate into `CosyVoice2Model.llm_job`'s worker
thread, so `--fp16` (default on CUDA) uses CosyVoice2's native mixed-precision path.
"""
import argparse
import contextlib
import json
import logging
import os
import random
import shutil
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _d in (_ROOT, os.path.join(_ROOT, 'tsa'), _HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np

if __package__:
    from .kokoro_synth import trim, tts_text
else:
    from kokoro_synth import trim, tts_text

COSYVOICE_REPO = 'https://github.com/QwenAudio/CosyVoice.git'
COSYVOICE_COMMIT = '06becc8476ae40d1cb9afe8143e7311e650a301c'
DEFAULT_HF_MODEL = 'FunAudioLLM/CosyVoice2-0.5B'

# L1 prompt pools and their share (Central-European airspace first, matching chatterbox_synth.POOL_W)
POOL_W = {
    'cs': 3.0, 'sk': 2.0, 'pl': 1.5, 'hu': 1.2, 'de': 1.5,
    'ro': 1.0, 'nl': 0.8, 'fr': 1.0, 'it': 1.0, 'es': 1.0,
    'en_accented': 2.0,
}
ZERO_SHOT_LANGS = frozenset({'en_accented', 'en'})


def load_pools(prompts_dir):
    """Load prompts.jsonl from scripts/build_omni_prompts.py, resolving relative WAV paths."""
    pools = {}
    manifest = os.path.join(prompts_dir, 'prompts.jsonl')
    with open(manifest, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = dict(row)
            wav = prompt['wav']
            if not os.path.isabs(wav):
                prompt['wav'] = os.path.join(prompts_dir, wav)
            pools.setdefault(prompt['lang'], []).append(prompt)
    return pools


def prompt_mode(prompt):
    """Zero-shot (with transcript) for English-accented prompts; cross-lingual for non-English L1."""
    if prompt.get('lang') in ZERO_SHOT_LANGS and str(prompt.get('text') or '').strip():
        return 'zero_shot'
    return 'cross_lingual'


def speaker_cache_id(prompt, mode=None):
    """Deterministic cache key for CosyVoice2's `add_zero_shot_spk` / `spk2info` table."""
    mode = mode or prompt_mode(prompt)
    lang = str(prompt.get('lang') or 'unk')
    speaker = str(prompt.get('speaker') or os.path.basename(prompt.get('wav', 'spk')))
    return f'{mode}:{lang}:{speaker}'


def pick_prompt(rng, pools, weights=POOL_W):
    """Sample (lang, prompt_dict, mode) weighted by Central-Europe-first POOL_W."""
    langs = [k for k in weights if pools.get(k) and weights[k] > 0]
    if not langs:
        raise ValueError('no prompt languages in pools match positive weights')
    lang = rng.choices(langs, weights=[weights[k] for k in langs])[0]
    prompt = rng.choice(pools[lang])
    return lang, prompt, prompt_mode(prompt)


def sample_speed(rng, role, speed_shift=0.15):
    """Fast-skewed speaking rate (real ATC ~4.8 words/s; ATCOs slightly faster than pilots)."""
    if role == 'atco':
        base = rng.triangular(1.00, 1.30, 1.22)
    else:
        base = rng.triangular(0.95, 1.25, 1.15)
    # Clamp to a safe HiFT mel-interpolation range (prevents <= 0 division or severe smearing).
    return round(max(0.65, min(1.55, base + speed_shift)), 3)


def ensure_speaker_cached(model, prompt, mode, cached, text_frontend=False):
    """Extract and cache a prompt's speaker/acoustic features once via `add_zero_shot_spk`."""
    spk_id = speaker_cache_id(prompt, mode)
    if spk_id in cached:
        return spk_id
    prompt_text = str(prompt.get('text') or '').strip() if mode == 'zero_shot' else ''
    if prompt_text and text_frontend:
        frontend = getattr(model, 'frontend', None)
        if frontend is not None and hasattr(frontend, 'text_normalize'):
            prompt_text = frontend.text_normalize(prompt_text, split=False, text_frontend=True)
    ok = model.add_zero_shot_spk(prompt_text, prompt['wav'], spk_id)
    if not ok:
        raise RuntimeError(f'CosyVoice add_zero_shot_spk failed for {spk_id}')
    cached.add(spk_id)
    return spk_id


def synthesize(model, tts, prompt, mode, speed, cached, text_frontend=False):
    """Run cached zero-shot or cross-lingual synthesis and concatenate output float32 chunks."""
    spk_id = ensure_speaker_cached(model, prompt, mode, cached, text_frontend=text_frontend)
    if mode == 'zero_shot':
        gen = model.inference_zero_shot(
            tts, '', '', zero_shot_spk_id=spk_id, stream=False, speed=speed, text_frontend=text_frontend,
        )
    else:
        gen = model.inference_cross_lingual(
            tts, '', zero_shot_spk_id=spk_id, stream=False, speed=speed, text_frontend=text_frontend,
        )
    chunks = []
    for item in gen:
        wav = item.get('tts_speech') if isinstance(item, dict) else item
        if wav is None:
            continue
        if hasattr(wav, 'detach'):
            wav = wav.detach().float().cpu().numpy()
        arr = np.asarray(wav, dtype=np.float32).reshape(-1)
        if arr.size:
            chunks.append(arr)
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)


def postprocess_audio(wav, sr_in, sr_out=16000, min_dur=0.5, max_dur=25.0, resample_fn=None):
    """Resample to 16 kHz, trim silence, validate bounds/finiteness, and peak-normalise to 0.9."""
    y = np.asarray(wav, dtype=np.float32).reshape(-1)
    if not y.size or not np.isfinite(y).all():
        return None
    if sr_in != sr_out:
        if resample_fn is None:
            import soxr
            resample_fn = soxr.resample
        y = np.asarray(resample_fn(y, sr_in, sr_out), dtype=np.float32).reshape(-1)
    y = trim(y, sr=sr_out)
    if not (int(min_dur * sr_out) <= len(y) <= int(max_dur * sr_out)):
        return None
    if not np.isfinite(y).all():
        return None
    peak = float(np.abs(y).max())
    if peak <= 0.0:
        return None
    return (y / (peak + 1e-9) * 0.9).astype(np.float32)


def build_manifest_row(
    *,
    audio_filepath,
    duration,
    text,
    tts,
    role,
    scenario,
    uid,
    prompt_lang,
    prompt_speaker,
    mode,
    speed,
    qc_wer=None,
    prompt_gender=None,
):
    """Construct one TSA/Nemotron manifest row with engine='cosyvoice' and prompt provenance."""
    row = {
        'audio_filepath': audio_filepath,
        'clean': audio_filepath,
        'always_fly': True,
        'duration': round(float(duration), 3),
        'text': text,
        'tts': tts,
        'target_lang': 'en-US',
        'lang': 'en',
        'role': role,
        'scenario': scenario,
        'voice': f'cosyvoice:{mode}:{prompt_lang}:{prompt_speaker}',
        'prompt_lang': prompt_lang,
        'prompt_speaker': prompt_speaker,
        'mode': mode,
        'speed': round(float(speed), 3),
        'accent': prompt_lang,      # enables QC_MAX_WER_ACCENT in train_nemotron.py
        'uid': uid,
        'engine': 'cosyvoice',
        'qc_wer': qc_wer,
    }
    if prompt_gender is not None:
        row['prompt_gender'] = prompt_gender
    return row


def load_done_uids(manifest_path):
    """Return UIDs already recorded in manifest_path, tolerating a truncated final line."""
    done = set()
    if not os.path.exists(manifest_path):
        return done
    with open(manifest_path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                done.add(json.loads(line)['uid'])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def add_cosyvoice_paths(cosyvoice_dir):
    """Add cloned CosyVoice repo and its Matcha-TTS submodule to sys.path."""
    if not cosyvoice_dir:
        return
    matcha_dir = os.path.join(cosyvoice_dir, 'third_party', 'Matcha-TTS')
    for path in (matcha_dir, cosyvoice_dir):
        if os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)


def resolve_model_dir(model_dir, cosyvoice_dir):
    """Resolve local CosyVoice2-0.5B directory or download via HuggingFace Hub when given an HF ID."""
    target = model_dir or os.path.join(cosyvoice_dir, 'pretrained_models', 'CosyVoice2-0.5B')
    if os.path.exists(target):
        return target
    if target.startswith('FunAudioLLM/'):
        from huggingface_hub import snapshot_download
        return snapshot_download(target)
    return target


def qc_worker(model_id):
    """Persistent Nemotron QC worker for cross-venv scoring. Stdout carries one JSON array per batch."""
    replies = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        import soundfile as sf
        import eval_asr as E
        from atc_norm import norm as _norm
        from tsa import metrics4 as M4

        model, processor = E.load_model(model_id)
        for line in sys.stdin:
            if not line.strip():
                continue
            batch = json.loads(line)
            wavs = [sf.read(row['clean'], dtype='float32')[0] for row in batch]
            hyps = E.transcribe(model, processor, wavs, 13, 'en-US', len(batch))
            scores = []
            for row, hyp in zip(batch, hyps):
                ref = _norm(row['text']).split()
                edits = M4.wer_counts(ref, _norm(hyp).split())[0]
                scores.append(round(edits / max(1, len(ref)), 3))
            print(json.dumps(scores), file=replies, flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Synthesize accented ATC English with CosyVoice2-0.5B.')
    ap.add_argument('--out', required=True, help='output dir (audio/*.flac + manifest.<seed>.jsonl)')
    ap.add_argument('--num', type=int, default=1000, help='number of utterances to generate')
    ap.add_argument('--prompts', required=True, help='dir with prompts.jsonl (VoxPopuli CC0 speaker prompts)')
    ap.add_argument('--seed', type=int, default=11, help='RNG seed (also shards manifest.<seed>.jsonl)')
    ap.add_argument('--prefix', default='cosy', help='UID prefix')
    ap.add_argument('--cosyvoice-dir', default=os.environ.get('COSYVOICE_DIR', '/content/CosyVoice'),
                    help='path to cloned QwenAudio/CosyVoice repo (containing third_party/Matcha-TTS)')
    ap.add_argument('--model-dir', default=os.environ.get('COSYVOICE_MODEL_DIR', ''),
                    help='local CosyVoice2-0.5B dir or HF repo id (default: <cosyvoice-dir>/pretrained_models/CosyVoice2-0.5B)')
    ap.add_argument('--speed-shift', type=float, default=0.15,
                    help='added to fast-skewed speaking rate (real ATC ~4.8 words/s)')
    ap.add_argument('--fp16', action=argparse.BooleanOptionalAction, default=True,
                    help='enable CosyVoice2 native FP16 AMP on CUDA (LLM+Flow FP16, HiFT FP32)')
    ap.add_argument('--text-frontend', action=argparse.BooleanOptionalAction, default=False,
                    help='enable CosyVoice wetext/ttsfrd normalization (default off: tts_text already normalizes)')
    ap.add_argument('--qc-model', default='nvidia/nemotron-3.5-asr-streaming-0.6b',
                    help="'' to disable inline ASR QC")
    ap.add_argument('--qc-python', default='',
                    help='Python interpreter with transformers>=5.13 for subprocess Nemotron QC (when CosyVoice uses a separate venv)')
    ap.add_argument('--qc-batch', type=int, default=32)
    args = ap.parse_args(argv)
    if args.num < 0 or args.qc_batch < 1:
        ap.error('--num must be nonnegative and --qc-batch must be positive')
    return args


def main(argv=None):
    a = parse_args(argv)
    os.makedirs(os.path.join(a.out, 'audio'), exist_ok=True)
    man_path = os.path.join(a.out, f'manifest.{a.seed}.jsonl')
    stem = f'{a.prefix}{a.seed}_'
    done = load_done_uids(man_path)
    n_ok = sum(uid.startswith(stem) for uid in done)
    if n_ok >= a.num:
        print('done', n_ok, flush=True)
        return

    pools = load_pools(a.prompts)
    langs = [k for k in POOL_W if pools.get(k)]
    if not langs:
        raise ValueError(f'no supported languages found in {a.prompts}/prompts.jsonl')
    print('prompt pools:', {k: len(pools[k]) for k in langs}, flush=True)

    import soundfile as sf
    import soxr
    import torch
    from tsa import atc_text as T

    add_cosyvoice_paths(a.cosyvoice_dir)
    from cosyvoice.cli.cosyvoice import CosyVoice2

    # CosyVoice's file_utils sets root logger to DEBUG; silence per-utterance chatter.
    logging.getLogger().setLevel(logging.WARNING)

    model_dir = resolve_model_dir(a.model_dir, a.cosyvoice_dir)
    use_fp16 = bool(a.fp16 and torch.cuda.is_available())
    model = CosyVoice2(model_dir, load_jit=False, load_trt=False, load_vllm=False, fp16=use_fp16)
    sr_out = int(getattr(model, 'sample_rate', 24000))

    # cosyvoice2.yaml resets global seeds to 1986 on load; re-seed per worker run.
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)

    cached_spks = set()
    pend, idx, consec_fail, seconds, t0 = [], 0, 0, 0.0, time.monotonic()

    with open(man_path, 'a', encoding='utf-8') as man, contextlib.ExitStack() as stack:
        qc_proc = None
        qc_inproc = None
        E = _norm = M4 = None
        if a.qc_model:
            qc_exe = (shutil.which(a.qc_python) or a.qc_python) if a.qc_python else ''
            if qc_exe and os.path.realpath(qc_exe) != os.path.realpath(sys.executable):
                qc_proc = subprocess.Popen(
                    [qc_exe, os.path.abspath(__file__), '--qc-worker', a.qc_model],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding='utf-8',
                )

                def _close_qc():
                    if qc_proc.stdin and not qc_proc.stdin.closed:
                        qc_proc.stdin.close()
                    try:
                        qc_proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        qc_proc.kill()
                        qc_proc.wait()

                stack.callback(_close_qc)
            else:
                import eval_asr as E
                from atc_norm import norm as _norm
                from tsa import metrics4 as M4
                try:
                    qc_inproc = E.load_model(a.qc_model)
                except ImportError as exc:
                    raise RuntimeError(
                        'In-process Nemotron QC failed (requires transformers>=5.13, while CosyVoice2 '
                        'requires transformers==4.51.3). Pass --qc-python "$(command -v python)" to run '
                        'QC in the host Colab environment, or --qc-model "" to disable inline QC.'
                    ) from exc

        def flush():
            nonlocal n_ok, seconds
            if not pend:
                return
            rows = []
            for item in pend:
                fn = os.path.join(a.out, 'audio', f'{item["uid"]}.flac')
                sf.write(fn, item['y'], 16000, subtype='PCM_16')
                rows.append(build_manifest_row(
                    audio_filepath=fn,
                    duration=len(item['y']) / 16000,
                    text=item['text'],
                    tts=item['tts'],
                    role=item['role'],
                    scenario=item['scenario'],
                    uid=item['uid'],
                    prompt_lang=item['prompt_lang'],
                    prompt_speaker=item['prompt_speaker'],
                    mode=item['mode'],
                    speed=item['speed'],
                    prompt_gender=item['prompt_gender'],
                ))
            scores = [None] * len(rows)
            if qc_proc is not None:
                print(json.dumps(rows), file=qc_proc.stdin, flush=True)
                reply = qc_proc.stdout.readline()
                if not reply:
                    raise RuntimeError('Nemotron QC worker exited without scores. Check --qc-python and --qc-model.')
                scores = json.loads(reply)
            elif qc_inproc is not None:
                hs = E.transcribe(qc_inproc[0], qc_inproc[1], [x['y'] for x in pend], 13, 'en-US', len(pend))
                for i, hyp in enumerate(hs):
                    ref = _norm(rows[i]['text']).split()
                    edits = M4.wer_counts(ref, _norm(hyp).split())[0]
                    scores[i] = round(edits / max(1, len(ref)), 3)
            for row, qw in zip(rows, scores):
                row['qc_wer'] = qw
                man.write(json.dumps(row) + '\n')
                seconds += row['duration']
                n_ok += 1
            man.flush()
            pend.clear()
            elapsed = max(time.monotonic() - t0, 1e-6)
            print(
                f'{n_ok}/{a.num} utts | {elapsed / 60:.1f} min | {seconds / elapsed:.2f}x real time '
                f'| cached_spks={len(cached_spks)}',
                flush=True,
            )

        while n_ok + len(pend) < a.num:
            uid = f'{stem}{idx:07d}'
            idx += 1
            if uid in done:
                continue
            seed_str = f'{a.prefix}-{a.seed}-{idx}'
            rng = random.Random(seed_str)
            text, segs, meta = T.sample(T.Gen(seed_str))
            if meta['lang'] != 'en' or not text.strip():
                continue
            prompt_lang, prompt, mode = pick_prompt(rng, pools)
            speed = sample_speed(rng, meta['role'], a.speed_shift)
            tts = tts_text(segs)
            if not tts:
                continue
            try:
                # Use no_grad (not inference_mode) because CosyVoice2Model spawns a worker thread
                # that reads cached spk2info tensors before entering Qwen2LM's inference_mode.
                with torch.no_grad():
                    raw = synthesize(
                        model, tts, prompt, mode, speed, cached_spks, text_frontend=a.text_frontend,
                    )
            except Exception as exc:                  # one bad item must not kill the run
                consec_fail += 1
                print('item failed:', repr(exc)[:200], flush=True)
                if consec_fail >= 20:
                    raise RuntimeError('20 consecutive CosyVoice synthesis failures; aborting') from exc
                continue
            y = postprocess_audio(raw, sr_out, 16000, resample_fn=soxr.resample)
            if y is None:
                continue
            consec_fail = 0
            pend.append({
                'uid': uid,
                'y': y,
                'text': text,
                'tts': tts,
                'role': meta['role'],
                'scenario': meta.get('scenario'),
                'prompt_lang': prompt_lang,
                'prompt_speaker': prompt['speaker'],
                'prompt_gender': prompt.get('gender'),
                'mode': mode,
                'speed': speed,
            })
            if len(pend) >= a.qc_batch:
                flush()
        flush()
    print('done', n_ok, flush=True)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--qc-worker']:
        qc_worker(sys.argv[2])
    else:
        main()
