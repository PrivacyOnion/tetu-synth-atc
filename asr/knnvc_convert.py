"""Convert clean synthetic ATC speech into real human speaker frames with kNN-VC.

Why: an ASR trained on 100 % synthetic TTS reaches ~3 % WER on held-out TTS but ~20 % on real
radio because the encoder learns TTS shortcuts (clean harmonics, vocoder fingerprint, regular
prosody). kNN-VC (Baas, van Niekerk, Kamper, Interspeech 2023; github.com/bshall/knn-vc, MIT)
replaces every WavLM-Large layer-6 frame of the source with the mean of its k nearest frames
from a target speaker's REAL recordings, then vocodes with a HiFi-GAN trained on prematched
WavLM features. Output waveforms are built from real human speech frames while keeping the words.

Verified against bshall/knn-vc (hubconf.py, matcher.py):
  - `get_features(path, weights=None, vad_trigger_level=0)` checks `type(path) in [str, Path]`
    (not `isinstance`, which fails on PosixPath/WindowsPath) and calls `torchaudio.load`; we load
    16 kHz mono float32 tensors via `soundfile` + `soxr` and pass `(1, T)` tensors directly.
  - `get_matching_set(wavs, weights=None, vad_trigger_level=7)` returns a CPU tensor and uses
    torchaudio VAD when `vad_trigger_level > 1`; we trim reference audio cleanly in numpy, pass
    `vad_trigger_level=0` by default, and move matching sets to GPU inside a bounded LRU cache.
  - `match(query_seq, matching_set, synth_set=None, topk=4, tgt_loudness_db=-16,
    target_duration=None, device=None)` is unbatched and returns a 1D CPU tensor; we pass
    `tgt_loudness_db=None` (postprocess_audio peak-normalises) and batch same-speaker kNN +
    HiFi-GAN `vocode((B, T, 1024))` where the API allows.

Usage (from repo root):
  python asr/knnvc_convert.py --in-manifest 'synth/*/manifest*.jsonl' --prompts prompts \\
      --out synth/knnvc --num 10000 --seed 11 --lang-weights 'cs:3,sk:2,pl:1.5'
  # Offline CPU smoke test:
  python asr/knnvc_convert.py --in-manifest 'synth/*/manifest*.jsonl' --prompts prompts \\
      --out /tmp/knnvc_dry --num 20 --dry-run
"""
import argparse
import collections
import contextlib
import dataclasses
import glob
import hashlib
import heapq
import inspect
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _d in (_ROOT, os.path.join(_ROOT, 'tsa'), _HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np

SR = 16000
TOPK_CHOICES = (2, 3, 4, 6)
DEFAULT_CACHE_SIZE = 64
DEFAULT_MIN_SPEAKER_SEC = 20.0
MAX_CONSEC_FAIL = 50
DEFAULT_LANG_WEIGHTS = (
    'cs:3,sk:2,pl:1.5,hu:1.2,de:1.5,ro:1,nl:0.8,fr:1,it:1,es:1,en_accented:2'
)
_LANG_RE = re.compile(r'^[A-Za-z][A-Za-z0-9_-]*$')


@dataclasses.dataclass(frozen=True)
class SourceItem:
    """One deduplicated clean source utterance sampled from --in-manifest."""

    uid: str
    src: dict
    root: Path
    clean_path: Path
    src_uid: str
    src_engine: str

    def resolve_audio_path(self) -> Path:
        if self.clean_path.is_absolute() or self.clean_path.exists():
            return self.clean_path
        return self.root / self.clean_path


@dataclasses.dataclass(frozen=True)
class TargetSpeaker:
    """One VoxPopuli target speaker aggregating ALL of that speaker's prompt wavs."""

    lang: str
    speaker: str
    wavs: tuple
    total_dur: float
    gender: str | None = None

    @property
    def key(self) -> tuple[str, str]:
        return (self.lang, self.speaker)


def lang_weights(value):
    """Parse 'cs:3,sk:2,pl:1.5' into a dict of nonnegative finite language weights."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return {str(k): float(v) for k, v in value.items()}
    s = str(value).strip()
    if not s:
        return {}
    weights = {}
    try:
        for item in s.split(','):
            part = item.strip()
            if not part:
                raise ValueError
            lang, weight = part.split(':')
            lang = lang.strip()
            w = float(weight.strip())
            if not _LANG_RE.match(lang) or not math.isfinite(w) or w < 0:
                raise ValueError
            weights[lang] = w
    except ValueError:
        raise argparse.ArgumentTypeError(
            'expected nonnegative weights like cs:3,sk:2,pl:1.5'
        ) from None
    return weights


def iter_jsonl(path):
    """Yield JSON dicts from a JSONL file, skipping blank or torn lines."""
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


def load_done_uids(manifest_path):
    """Return UIDs already recorded in manifest_path, tolerating a truncated final line."""
    path = Path(manifest_path)
    if not path.exists():
        return set()
    done = set()
    for row in iter_jsonl(path):
        uid = row.get('uid')
        if uid is not None:
            done.add(str(uid))
    return done


def make_uid(prefix, seed, src_engine, src_uid):
    """Deterministic seeded hash UID independent of manifest ordering and --num."""
    digest = hashlib.blake2b(
        json.dumps([int(seed), str(src_engine), str(src_uid)]).encode('utf-8'),
        digest_size=12,
    ).hexdigest()
    return f'{prefix}{seed}_{digest}'


def iter_sources(pattern, seed, prefix='knnvc'):
    """Stream deduplicated clean source utterances from comma-separated manifest globs."""
    paths = set()
    for raw_pat in str(pattern).split(','):
        pat = raw_pat.strip()
        if not pat:
            continue
        matched = glob.glob(pat, recursive=True)
        if matched:
            for p in matched:
                if os.path.isfile(p):
                    paths.add(Path(p))
        elif os.path.isfile(pat):
            paths.add(Path(pat))

    seen = set()
    for path in sorted(paths):
        for src in iter_jsonl(path):
            clean = src.get('clean', src.get('audio_filepath'))
            text = str(src.get('text') or '').strip()
            if not clean or not text:
                continue
            if src.get('engine') == 'knnvc' or 'vc_target' in src or 'src_uid' in src:
                continue
            src_engine = str(src.get('engine') or 'piper')
            src_uid = str(src.get('uid') or Path(clean).stem)
            key = (src_engine, src_uid)
            if key in seen:
                continue
            seen.add(key)
            uid = make_uid(prefix, seed, src_engine, src_uid)
            yield SourceItem(
                uid=uid,
                src=src,
                root=path.parent,
                clean_path=Path(clean),
                src_uid=src_uid,
                src_engine=src_engine,
            )


def sample_sources(pattern, num, seed, prefix='knnvc', extra=0):
    """Sample up to num (+ extra reserve) sources in deterministic seeded hash order."""
    limit = max(0, int(num) + max(0, int(extra)))
    if limit == 0:
        return []
    return heapq.nsmallest(limit, iter_sources(pattern, seed, prefix), key=lambda item: item.uid)


def _probe_wav_duration(path):
    """Fast header-only audio duration lookup via soundfile."""
    try:
        import soundfile as sf
        return float(sf.info(str(path)).duration)
    except Exception:
        return 0.0


def group_speakers(prompt_rows, prompts_dir, probe_duration=False):
    """Group prompts.jsonl rows by (lang, speaker), aggregating all prompt wavs per speaker."""
    prompts_dir = Path(prompts_dir)
    grouped = collections.OrderedDict()
    for row in prompt_rows:
        lang = str(row.get('lang') or '').strip()
        speaker = str(row.get('speaker') or '').strip()
        wav = str(row.get('wav') or '').strip()
        if not lang or not speaker or not wav:
            continue
        wav_path = Path(wav)
        if not wav_path.is_absolute():
            wav_path = prompts_dir / wav_path
        key = (lang, speaker)
        entry = grouped.get(key)
        if entry is None:
            entry = {
                'lang': lang,
                'speaker': speaker,
                'wavs': [],
                'seen_wavs': set(),
                'total_dur': 0.0,
                'gender': row.get('gender'),
            }
            grouped[key] = entry
        wav_norm = str(wav_path)
        if wav_norm in entry['seen_wavs']:
            continue
        entry['seen_wavs'].add(wav_norm)
        entry['wavs'].append(wav_path)
        raw_dur = row.get('dur', row.get('duration'))
        dur = None
        if raw_dur is not None:
            try:
                val = float(raw_dur)
                if math.isfinite(val) and val > 0:
                    dur = val
            except (TypeError, ValueError):
                dur = None
        if dur is None and probe_duration and wav_path.exists():
            dur = _probe_wav_duration(wav_path)
        entry['total_dur'] += dur or 0.0
        if entry['gender'] is None and row.get('gender') is not None:
            entry['gender'] = row.get('gender')

    return [
        TargetSpeaker(
            lang=e['lang'],
            speaker=e['speaker'],
            wavs=tuple(e['wavs']),
            total_dur=round(e['total_dur'], 3),
            gender=e['gender'],
        )
        for e in grouped.values()
        if e['wavs']
    ]


class TargetPool:
    """Language-weighted target speaker sampler preferring speakers with >= min_speaker_sec."""

    def __init__(self, speakers, weights=None, min_speaker_sec=DEFAULT_MIN_SPEAKER_SEC):
        self.weights = dict(weights) if weights else {}
        self.min_speaker_sec = float(min_speaker_sec)
        by_lang = collections.defaultdict(list)
        for spk in speakers:
            if self.weights.get(spk.lang, 1.0) > 0:
                by_lang[spk.lang].append(spk)
        if not by_lang:
            raise ValueError('no target speakers with positive language weight')

        self.langs = sorted(by_lang)
        self.pool = {}
        self.speaker_weights = {}
        self.preferred_counts = {}
        for lang in self.langs:
            all_spks = by_lang[lang]
            preferred = [s for s in all_spks if s.total_dur >= self.min_speaker_sec]
            self.preferred_counts[lang] = len(preferred)
            if preferred:
                self.pool[lang] = preferred
                self.speaker_weights[lang] = None
            else:
                # Fallback when no speaker in this language reaches min_speaker_sec:
                # keep the language usable and favour longer speakers.
                self.pool[lang] = all_spks
                durs = [max(s.total_dur, 0.1) for s in all_spks]
                self.speaker_weights[lang] = durs if len(set(durs)) > 1 else None

        if self.weights:
            self._lang_w = [float(self.weights.get(k, 1.0)) for k in self.langs]
        else:
            # Without explicit language weights, every eligible speaker is equiprobable.
            self._lang_w = [float(len(self.pool[k])) for k in self.langs]

    def pick(self, rng):
        lang = rng.choices(self.langs, weights=self._lang_w, k=1)[0]
        spks = self.pool[lang]
        sw = self.speaker_weights[lang]
        if sw is None:
            return rng.choice(spks)
        return rng.choices(spks, weights=sw, k=1)[0]


class MatchingSetCache:
    """Bounded LRU cache for per-speaker matching sets (e.g. GPU tensors)."""

    def __init__(self, maxsize=DEFAULT_CACHE_SIZE, on_evict=None):
        if int(maxsize) < 1:
            raise ValueError('cache maxsize must be >= 1')
        self.maxsize = int(maxsize)
        self.on_evict = on_evict
        self._data = collections.OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def __len__(self):
        return len(self._data)

    def __contains__(self, key):
        return key in self._data

    def get(self, key, default=None):
        if key not in self._data:
            return default
        self._data.move_to_end(key)
        self.hits += 1
        return self._data[key]

    def put(self, key, value):
        if key in self._data:
            self._data.move_to_end(key)
            self._data[key] = value
            return
        while len(self._data) >= self.maxsize:
            old_key, old_val = self._data.popitem(last=False)
            self.evictions += 1
            if self.on_evict is not None:
                self.on_evict(old_key, old_val)
            del old_val
        self._data[key] = value

    def get_or_build(self, key, builder):
        if key in self._data:
            self._data.move_to_end(key)
            self.hits += 1
            return self._data[key]
        self.misses += 1
        val = builder()
        self.put(key, val)
        return val

    def clear(self):
        while self._data:
            old_key, old_val = self._data.popitem(last=False)
            if self.on_evict is not None:
                self.on_evict(old_key, old_val)
            del old_val


def sample_topk(rng, topk=4, random_topk=True):
    """Pick kNN topk in {2, 3, 4, 6} by default, or use fixed topk when random_topk=False."""
    if random_topk:
        return rng.choice(TOPK_CHOICES)
    return int(topk)


def trim(y, sr=SR, margin=0.04):
    """Cut leading/trailing silence (matching kokoro_synth.trim / cosyvoice_synth)."""
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if not y.size:
        return y
    env = np.convolve(np.abs(y), np.ones(160, dtype=np.float32) / 160.0, mode='same')
    act = np.flatnonzero(env > 0.02 * (env.max() + 1e-9))
    if not len(act):
        return y
    m = int(margin * sr)
    return y[max(0, act[0] - m):min(len(y), act[-1] + m)]


def postprocess_audio(wav, sr_in=SR, sr_out=SR, min_dur=0.5, max_dur=25.0, resample_fn=None):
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


def load_audio_16k(path, sr_out=SR, resample_fn=None):
    """Load mono float32 audio at 16 kHz via soundfile (+ soxr resample if needed)."""
    import soundfile as sf

    y, sr = sf.read(str(path), dtype='float32', always_2d=False)
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.reshape(-1)
    if not y.size or not np.isfinite(y).all():
        raise ValueError(f'Empty or non-finite audio: {path}')
    if sr != sr_out:
        if resample_fn is None:
            import soxr
            resample_fn = soxr.resample
        y = np.asarray(resample_fn(y, sr, sr_out), dtype=np.float32).reshape(-1)
    return np.ascontiguousarray(y, dtype=np.float32)


def source_asr_lang(src):
    """Infer ASR language tag for optional Nemotron inline QC."""
    tl = src.get('target_lang')
    if tl in ('en-US', 'fr-FR'):
        return tl
    return 'fr-FR' if src.get('lang') == 'fr' else 'en-US'


def build_manifest_row(item, target, topk, audio_path, samples, qc_wer=None):
    """Build one TSA/Nemotron manifest row with kNN-VC provenance fields."""
    src = item.src
    path_str = str(audio_path)
    return {
        'audio_filepath': path_str,
        'clean': path_str,
        'always_fly': True,
        'duration': round(int(samples) / SR, 3),
        'text': src['text'],
        'tts': src.get('tts'),
        'lang': src.get('lang', 'en'),
        'role': src.get('role'),
        'scenario': src.get('scenario'),
        'uid': item.uid,
        'engine': 'knnvc',
        'src_uid': item.src_uid,
        'src_engine': item.src_engine,
        'target_lang': target.lang,
        'target_speaker': target.speaker,
        'topk': int(topk),
        'accent': target.lang,
        'qc_wer': qc_wer,
    }


def _speaker_order_key(seed, target, duration):
    """Group utterances by target speaker for ~100 % LRU hits while interleaving languages."""
    h = hashlib.blake2b(
        json.dumps([int(seed), target.lang, target.speaker]).encode('utf-8'),
        digest_size=8,
    ).hexdigest()
    return (h, target.lang, target.speaker, float(duration or 0.0))


def _stft_frames(y, n_fft=512, hop=160):
    """Pure-numpy framed Hann-windowed STFT."""
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    n_frames = 1 + (len(y) - n_fft) // hop
    rem = (len(y) - n_fft) % hop
    if rem:
        y = np.pad(y, (0, hop - rem))
        n_frames += 1
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    win = np.hanning(n_fft).astype(np.float32)
    frames = y[idx] * win[None, :]
    return np.fft.rfft(frames, axis=-1), win


def _istft_frames(spec, win, out_len, hop=160):
    """Pure-numpy overlap-add iSTFT with COLA window normalisation."""
    frames = np.fft.irfft(spec, n=len(win), axis=-1).astype(np.float32) * win[None, :]
    n_frames, n_fft = frames.shape
    total = (n_frames - 1) * hop + n_fft
    out = np.zeros(total, dtype=np.float32)
    norm = np.zeros(total, dtype=np.float32)
    win2 = win * win
    for i in range(n_frames):
        s = i * hop
        out[s:s + n_fft] += frames[i]
        norm[s:s + n_fft] += win2
    out /= np.maximum(norm, 1e-6)
    return out[:out_len]


def _smooth_1d(arr, width):
    w = max(1, int(width))
    if w <= 1:
        return arr
    pad_l = w // 2
    pad_r = w - 1 - pad_l
    padded = np.pad(arr, ((0, 0), (pad_l, pad_r)), mode='edge')
    zeros = np.zeros((padded.shape[0], 1), dtype=np.float32)
    cs = np.concatenate([zeros, np.cumsum(padded, axis=-1, dtype=np.float32)], axis=-1)
    return (cs[:, w:] - cs[:, :-w]) / float(w)


def spectral_smooth_convert(src_wav, target_env, topk=4):
    """Pitch-preserving spectral envelope smoothing in pure numpy (for --dry-run on CPU)."""
    y = np.asarray(src_wav, dtype=np.float32).reshape(-1)
    if not y.size:
        return y
    spec, win = _stft_frames(y, n_fft=512, hop=160)
    mag = np.abs(spec).astype(np.float32)
    phase = spec / np.maximum(mag, 1e-8)

    # Preserve fine harmonic/pitch structure while smoothing broad spectral envelope toward target.
    width = max(3, 2 * int(topk) + 1)
    src_env = _smooth_1d(mag, width)
    fine = mag / np.maximum(src_env, 1e-6)
    if target_env is not None and target_env.shape == (mag.shape[1],):
        scale = float(np.mean(src_env) / max(float(np.mean(target_env)), 1e-6))
        blended_env = 0.7 * src_env + 0.3 * (target_env[None, :] * scale)
    else:
        blended_env = src_env
    new_spec = (fine * blended_env) * phase
    return _istft_frames(new_spec, win, len(y), hop=160)


class DryRunConverter:
    """Offline CPU fake kNN-VC converter using numpy spectral smoothing and the real LRU cache."""

    def __init__(self, cache_size=DEFAULT_CACHE_SIZE):
        self.cache = MatchingSetCache(maxsize=cache_size)
        self.sr = SR

    def _build_matching_set(self, speaker):
        envs = []
        for wav_path in speaker.wavs:
            try:
                y = load_audio_16k(wav_path)
            except Exception:
                continue
            spec, _ = _stft_frames(y, n_fft=512, hop=160)
            envs.append(np.abs(spec).mean(axis=0).astype(np.float32))
        if not envs:
            raise RuntimeError(f'No readable reference wavs for speaker {speaker.key}')
        env = np.mean(np.stack(envs, axis=0), axis=0)
        return _smooth_1d(env[None, :], 7)[0]

    def convert_batch(self, wavs, speaker, topks):
        tgt_env = self.cache.get_or_build(speaker.key, lambda: self._build_matching_set(speaker))
        return [spectral_smooth_convert(y, tgt_env, topk=k) for y, k in zip(wavs, topks, strict=True)]


@contextlib.contextmanager
def _allow_legacy_hub_checkpoints():
    """PyTorch >= 2.6 defaults weights_only=True, which can fail on bshall/knn-vc .pt files."""
    import torch

    orig = torch.hub.load_state_dict_from_url
    sig = inspect.signature(orig)
    if 'weights_only' not in sig.parameters:
        yield
        return

    def _patched(*args, **kwargs):
        kwargs.setdefault('weights_only', False)
        return orig(*args, **kwargs)

    torch.hub.load_state_dict_from_url = _patched
    try:
        yield
    finally:
        torch.hub.load_state_dict_from_url = orig


def load_knnvc_model(device=None, prematched=True):
    """Load bshall/knn-vc (WavLM-Large + prematched HiFi-GAN) via torch.hub."""
    import torch

    if not device:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with _allow_legacy_hub_checkpoints():
        model = torch.hub.load(
            'bshall/knn-vc',
            'knn_vc',
            prematched=prematched,
            trust_repo=True,
            pretrained=True,
            device=device,
        )
    return model, device


class KnnVCConverter:
    """Wrapper around bshall/knn-vc KNeighborsVC with GPU LRU matching-set cache and batching."""

    def __init__(
        self,
        model,
        device='cuda',
        cache_size=DEFAULT_CACHE_SIZE,
        vad_trigger_level=0.0,
        max_speaker_sec=0.0,
        sim_chunk_elems=16_000_000,
    ):
        self.model = model
        self.device = device
        self.vad_trigger_level = float(vad_trigger_level)
        self.max_speaker_sec = float(max_speaker_sec)
        self.sim_chunk_elems = int(sim_chunk_elems)
        self.sr = int(getattr(model, 'sr', SR))
        self.hop_length = int(getattr(model, 'hop_length', 320))
        self.cache = MatchingSetCache(maxsize=cache_size)

    def _build_matching_set(self, speaker):
        import torch

        tensors = []
        total_samples = 0
        max_samples = int(self.max_speaker_sec * self.sr) if self.max_speaker_sec > 0 else 0
        for wav_path in speaker.wavs:
            try:
                y = load_audio_16k(wav_path, sr_out=self.sr)
            except Exception:
                continue
            if self.vad_trigger_level == 0.0:
                trimmed = trim(y, sr=self.sr)
                if len(trimmed) >= int(0.05 * self.sr):
                    y = trimmed
            if max_samples and total_samples + len(y) > max_samples:
                rem = max_samples - total_samples
                if rem >= int(0.25 * self.sr):
                    tensors.append(torch.from_numpy(y[:rem]).unsqueeze(0))
                    total_samples += rem
                break
            tensors.append(torch.from_numpy(y).unsqueeze(0))
            total_samples += len(y)
        if not tensors:
            raise RuntimeError(f'No readable reference wavs for speaker {speaker.key}')

        with torch.inference_mode():
            ms = self.model.get_matching_set(tensors, vad_trigger_level=self.vad_trigger_level)
            if not isinstance(ms, torch.Tensor) or ms.numel() == 0:
                raise RuntimeError(f'Empty matching set for speaker {speaker.key}')
            return ms.to(self.device)

    def _match_single(self, query_seq, matching_set, topk):
        k = max(1, min(int(topk), int(matching_set.shape[0])))
        out = self.model.match(
            query_seq,
            matching_set,
            topk=k,
            tgt_loudness_db=None,
            device=self.device,
        )
        return out.detach().float().cpu().numpy().reshape(-1)

    def _match_and_vocode_batch(self, queries, matching_set, topks):
        """Exact cosine kNN over concatenated queries + batched HiFi-GAN vocode on GPU."""
        import torch
        import torch.nn.functional as F

        if any(q.ndim != 2 or q.shape[0] == 0 for q in queries):
            raise ValueError('empty or malformed WavLM query features')
        n_ref = int(matching_set.shape[0])
        ks = [max(1, min(int(k), n_ref)) for k in topks]
        max_k = max(ks)
        lengths = [int(q.shape[0]) for q in queries]

        m_gpu = matching_set.to(self.device)
        m_unit = F.normalize(m_gpu.float(), dim=-1)
        q_cat = torch.cat([q.to(self.device) for q in queries], dim=0)
        q_unit = F.normalize(q_cat.float(), dim=-1)

        # Chunk along query frames so similarity matrix stays bounded in VRAM even for long ref sets.
        rows_per_chunk = max(1, self.sim_chunk_elems // max(1, n_ref))
        idx_chunks = []
        for start in range(0, q_unit.shape[0], rows_per_chunk):
            sim = q_unit[start:start + rows_per_chunk] @ m_unit.T
            idx_chunks.append(sim.topk(k=max_k, largest=True, dim=-1).indices)
        all_indices = torch.cat(idx_chunks, dim=0)

        matched_list = []
        offset = 0
        for length, k in zip(lengths, ks, strict=True):
            sub_idx = all_indices[offset:offset + length, :k]
            matched_list.append(m_gpu[sub_idx].mean(dim=1))
            offset += length

        padded = torch.nn.utils.rnn.pad_sequence(matched_list, batch_first=True)
        wavs = self.model.vocode(padded).detach().float().cpu().numpy()
        if wavs.ndim == 1:
            wavs = wavs[None, :]
        return [wavs[i, :length * self.hop_length].copy() for i, length in enumerate(lengths)]

    def convert_batch(self, wavs, speaker, topks):
        import torch

        matching_set = self.cache.get_or_build(
            speaker.key, lambda: self._build_matching_set(speaker)
        )
        with torch.inference_mode():
            queries = [
                self.model.get_features(
                    torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)).unsqueeze(0),
                    vad_trigger_level=0,
                )
                for y in wavs
            ]
            if len(queries) > 1 and hasattr(self.model, 'vocode'):
                return self._match_and_vocode_batch(queries, matching_set, topks)
            return [
                self._match_single(q, matching_set, k)
                for q, k in zip(queries, topks, strict=True)
            ]


class _TrackExplicitTopk(argparse.Action):
    """Record explicit --topk while keeping default=4."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, '_topk_explicit', True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description='Convert clean synthetic ATC clips to real VoxPopuli human frames via kNN-VC.'
    )
    ap.add_argument(
        '--in-manifest',
        required=True,
        metavar='GLOBS',
        help='comma-separated globs of input TSA manifests with clean 16 kHz audio and text',
    )
    ap.add_argument(
        '--prompts',
        required=True,
        type=Path,
        help='comma list: dir with prompts.jsonl or manifest.jsonl (human_twins.py pool), or a .jsonl; VoxPopuli CC0',
    )
    ap.add_argument(
        '--out',
        required=True,
        type=Path,
        help='output dir (audio/<uid>.flac + manifest.<seed>.jsonl)',
    )
    ap.add_argument('--num', type=int, default=1000, help='number of utterances to convert')
    ap.add_argument(
        '--seed',
        type=int,
        default=11,
        help='RNG seed (also shards output as manifest.<seed>.jsonl)',
    )
    ap.add_argument('--prefix', default='knnvc', help='UID prefix')
    ap.add_argument(
        '--topk',
        type=int,
        default=4,
        action=_TrackExplicitTopk,
        help='kNN neighbours (default 4; omit for random topk in {2,3,4,6})',
    )
    ap.add_argument(
        '--random-topk',
        action=argparse.BooleanOptionalAction,
        default=None,
        help='sample topk randomly in {2,3,4,6} per utterance (default True unless --topk is set)',
    )
    ap.add_argument(
        '--lang-weights',
        type=lang_weights,
        default=lang_weights(DEFAULT_LANG_WEIGHTS),
        help="language weights like 'cs:3,sk:2,pl:1.5' (unlisted=1, 0=exclude, ''=equiprobable)",
    )
    ap.add_argument(
        '--cache-size',
        type=int,
        default=DEFAULT_CACHE_SIZE,
        help='GPU LRU cache capacity in target speakers (default 64)',
    )
    ap.add_argument(
        '--min-speaker-sec',
        type=float,
        default=DEFAULT_MIN_SPEAKER_SEC,
        help='prefer target speakers with at least this many seconds of prompt audio (default 20)',
    )
    ap.add_argument(
        '--max-speaker-sec',
        type=float,
        default=0.0,
        help='optional cap on total reference seconds per speaker (0 = use ALL prompt wavs)',
    )
    ap.add_argument(
        '--batch-size',
        type=int,
        default=8,
        help='same-speaker batch size for batched kNN + HiFi-GAN vocoding (default 8)',
    )
    ap.add_argument(
        '--qc-model',
        default='',
        help="optional Nemotron ASR model id for inline QC (default '' = off)",
    )
    ap.add_argument('--qc-batch', type=int, default=32, help='batch size for manifest flush and QC')
    ap.add_argument(
        '--vad-trigger-level',
        type=float,
        default=0.0,
        help='kNN-VC get_matching_set vad_trigger_level (default 0: trim silence in numpy instead)',
    )
    ap.add_argument(
        '--device',
        default='',
        help="torch device ('cuda' or 'cpu'; empty = auto)",
    )
    ap.add_argument(
        '--dry-run',
        action='store_true',
        help='offline CPU test mode: no torch.hub download, numpy spectral smoothing converter',
    )
    a = ap.parse_args(argv)
    if a.num < 0 or a.topk < 1 or a.cache_size < 1 or a.batch_size < 1 or a.qc_batch < 1:
        ap.error('--num >= 0 and --topk, --cache-size, --batch-size, --qc-batch must be >= 1')
    if a.min_speaker_sec < 0 or a.max_speaker_sec < 0 or a.vad_trigger_level < 0:
        ap.error('--min-speaker-sec, --max-speaker-sec, and --vad-trigger-level must be >= 0')
    explicit_topk = getattr(a, '_topk_explicit', False)
    if a.random_topk is None:
        a.random_topk = not explicit_topk
    return a


def _assign_jobs(items, targets, topk, random_topk, seed):
    """Deterministically assign (target_speaker, topk) per UID and group by target speaker."""
    assigned = []
    for item in items:
        rng = random.Random(item.uid)
        target = targets.pick(rng)
        k = sample_topk(rng, topk=topk, random_topk=random_topk)
        assigned.append((item, target, k))
    assigned.sort(key=lambda t: _speaker_order_key(seed, t[1], t[0].src.get('duration')))
    return assigned


def run(a, converter, targets, candidates, done, manifest_path, max_consec_fail=MAX_CONSEC_FAIL):
    """Run conversion loop with speaker-grouped batching, resume, failure isolation, and optional QC."""
    import soundfile as sf

    out_audio = Path(a.out) / 'audio'
    out_audio.mkdir(parents=True, exist_ok=True)

    stem = f'{a.prefix}{a.seed}_'
    n_ok = sum(uid.startswith(stem) for uid in done)
    if n_ok >= a.num:
        print(f'done {n_ok}', flush=True)
        return n_ok

    pending_sources = [c for c in candidates if c.uid not in done]
    if not pending_sources:
        print(f'done {n_ok}', flush=True)
        return n_ok

    qc = None
    E = _norm = M4 = None
    if a.qc_model:
        import eval_asr as E
        from atc_norm import norm as _norm
        from tsa import metrics4 as M4
        qc = E.load_model(a.qc_model)

    pend = []
    seconds = 0.0
    consec_fail = 0
    t0 = time.monotonic()

    man_file = Path(manifest_path)
    needs_newline = False
    if man_file.exists() and man_file.stat().st_size > 0:
        with man_file.open('rb') as bf:
            bf.seek(-1, os.SEEK_END)
            needs_newline = bf.read(1) != b'\n'

    with man_file.open('a', encoding='utf-8') as man:
        if needs_newline:
            man.write('\n')
            man.flush()
        def flush():
            nonlocal n_ok, seconds
            if not pend:
                return
            qc_wers = [None] * len(pend)
            if qc is not None:
                by_lang = collections.defaultdict(list)
                for idx, entry in enumerate(pend):
                    by_lang[source_asr_lang(entry['item'].src)].append(idx)
                for asr_lang, idxs in by_lang.items():
                    hyps = E.transcribe(
                        qc[0], qc[1], [pend[i]['y'] for i in idxs], 13, asr_lang, a.qc_batch
                    )
                    for i, hyp in zip(idxs, hyps, strict=True):
                        ref = _norm(pend[i]['item'].src['text']).split()
                        edits = M4.wer_counts(ref, _norm(hyp).split())[0]
                        qc_wers[i] = round(edits / max(1, len(ref)), 3)

            for entry, qw in zip(pend, qc_wers, strict=True):
                item = entry['item']
                y = entry['y']
                audio_path = out_audio / f'{item.uid}.flac'
                sf.write(audio_path, y, SR, subtype='PCM_16')
                row = build_manifest_row(
                    item, entry['target'], entry['topk'], audio_path, len(y), qc_wer=qw
                )
                man.write(json.dumps(row) + '\n')
                done.add(item.uid)
                seconds += row['duration']
                n_ok += 1
            man.flush()
            pend.clear()
            elapsed = max(time.monotonic() - t0, 1e-6)
            print(
                f'{n_ok}/{a.num} utts | {elapsed / 60:.1f} min | {seconds / elapsed:.2f}x real time',
                flush=True,
            )

        def record_failure(reason, exc=None):
            nonlocal consec_fail
            consec_fail += 1
            print(f'item failed ({consec_fail}/{max_consec_fail}): {reason}', flush=True)
            if consec_fail >= max_consec_fail:
                flush()
                msg = f'{max_consec_fail} consecutive kNN-VC conversion failures; aborting'
                if exc is not None:
                    raise RuntimeError(msg) from exc
                raise RuntimeError(msg)

        def accept_output(item, target, k, raw_wav):
            nonlocal consec_fail
            y = postprocess_audio(raw_wav, sr_in=converter.sr, sr_out=SR)
            if y is None:
                record_failure(f'postprocess rejected {item.uid}')
                return
            consec_fail = 0
            pend.append({'item': item, 'target': target, 'topk': k, 'y': y})
            if len(pend) >= a.qc_batch:
                flush()

        def process_speaker_chunk(target, chunk):
            # Load source wavs individually so one corrupt file never blocks the rest of the chunk.
            loaded = []
            for item, k in chunk:
                if n_ok + len(pend) >= a.num:
                    break
                try:
                    wav = load_audio_16k(item.resolve_audio_path(), sr_out=converter.sr)
                except Exception as exc:
                    record_failure(f'{item.uid}: {repr(exc)[:180]}', exc)
                    continue
                loaded.append((item, k, wav))
            if not loaded:
                return

            try:
                out_wavs = converter.convert_batch(
                    [w for _, _, w in loaded], target, [k for _, k, _ in loaded]
                )
                if len(out_wavs) != len(loaded):
                    raise RuntimeError('converter returned mismatched batch length')
            except Exception as batch_exc:
                if len(loaded) == 1:
                    item = loaded[0][0]
                    record_failure(f'{item.uid}: {repr(batch_exc)[:180]}', batch_exc)
                    return
                # Batch failed: isolate each item so one bad clip never kills good clips.
                for item, k, wav in loaded:
                    if n_ok + len(pend) >= a.num:
                        break
                    try:
                        single_out = converter.convert_batch([wav], target, [k])[0]
                    except Exception as exc:
                        record_failure(f'{item.uid}: {repr(exc)[:180]}', exc)
                        continue
                    accept_output(item, target, k, single_out)
                return

            for (item, k, _), raw_wav in zip(loaded, out_wavs, strict=True):
                if n_ok + len(pend) >= a.num:
                    break
                accept_output(item, target, k, raw_wav)

        cursor = 0
        while n_ok + len(pend) < a.num and cursor < len(pending_sources):
            need = a.num - (n_ok + len(pend))
            wave = pending_sources[cursor:cursor + need]
            cursor += len(wave)
            assigned = _assign_jobs(wave, targets, a.topk, a.random_topk, a.seed)

            # Group consecutive same-speaker items into batches of size a.batch_size.
            idx = 0
            while idx < len(assigned) and n_ok + len(pend) < a.num:
                target = assigned[idx][1]
                chunk = []
                while (
                    idx < len(assigned)
                    and assigned[idx][1].key == target.key
                    and len(chunk) < a.batch_size
                ):
                    chunk.append((assigned[idx][0], assigned[idx][2]))
                    idx += 1
                process_speaker_chunk(target, chunk)

        flush()

    print(f'done {n_ok}', flush=True)
    return n_ok


def main(argv=None):
    a = parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    manifest_path = Path(a.out) / f'manifest.{a.seed}.jsonl'
    done = load_done_uids(manifest_path)
    stem = f'{a.prefix}{a.seed}_'
    n_done = sum(uid.startswith(stem) for uid in done)
    if n_done >= a.num:
        print(f'done {n_done}', flush=True)
        return n_done

    reserve = max(a.num, MAX_CONSEC_FAIL * 2) + len(done)
    candidates = sample_sources(a.in_manifest, a.num, a.seed, a.prefix, extra=reserve)
    if not candidates:
        raise SystemExit('no clean source rows matched --in-manifest (rows need clean and text)')
    if not any(c.uid not in done for c in candidates):
        print(f'done {n_done}', flush=True)
        return n_done

    # --prompts: comma list of a prompts dir (prompts.jsonl), a human_twins.py pool dir (manifest.jsonl) or a .jsonl
    speakers = []
    for spec in [x.strip() for x in str(a.prompts).split(',') if x.strip()]:
        p = Path(spec)
        man = p if p.suffix == '.jsonl' else next((p / f for f in ('prompts.jsonl', 'manifest.jsonl') if (p / f).exists()), None)
        if man is None or not man.exists():
            raise SystemExit(f'prompts manifest not found under {spec}')
        speakers += group_speakers(iter_jsonl(man), man.parent, probe_duration=True)
    targets = TargetPool(speakers, weights=a.lang_weights, min_speaker_sec=a.min_speaker_sec)

    if a.dry_run:
        converter = DryRunConverter(cache_size=a.cache_size)
    else:
        model, device = load_knnvc_model(device=a.device or None, prematched=True)
        converter = KnnVCConverter(
            model,
            device=device,
            cache_size=a.cache_size,
            vad_trigger_level=a.vad_trigger_level,
            max_speaker_sec=a.max_speaker_sec,
        )

    return run(a, converter, targets, candidates, done, manifest_path)


if __name__ == '__main__':
    main()
