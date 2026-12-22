"""Fine-tune nvidia/nemotron-3.5-asr-streaming-0.6b on TSA synthetic ATC speech (plain PyTorch + transformers).

Key points
- Multi-latency cache-aware training: every step samples a right context r in {0,1,3,6,13} (80 ms .. 1.12 s) and
  runs the encoder with the exact chunked-limited mask used in streaming, so ONE model serves every latency.
- Long-form robustness: with prob --p-concat, 2-4 transmissions are concatenated (with radio gaps) into a
  single 5-20 s training clip, so 20 s real segments are in-distribution.
- On-the-fly physical VHF radio (tsa.radio4) from the clean TTS render with prob --p-fly (infinite channel
  diversity), otherwise one of the pre-rendered radio realisations is used.
- Memory-safe RNN-T: the (B, T, U+1, V=13k) joint only exists one gradient-checkpointed time slice at a time
  (--joint-chunk frames), loss = pure-PyTorch RNN-T (asr/rnnt_loss.py).
- Targets are tokenised with the ORIGINAL NeMo SentencePiece model (HF tokenizer segments differently).
- Targets are normalised ATC words (lowercase, no punctuation, numbers spelled) = the evaluation convention.
- Optional --adv-engine learns to classify the training spec while reversing its gradient into the encoder.
- Model selection never touches the test sets: dev = a fixed subset of UWB-ATCC *train* split (and/or synth val).

usage:
  python asr/train_nemotron.py --train synth/v1/manifest.jsonl:1.0 --dev-uwb-train 400 --out runs/ft_v1
"""
import argparse
import io
import json
import math
import os
import random
import re
import shutil
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _d in (_HERE, _ROOT, os.path.join(_ROOT, 'tsa')):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import soundfile as sf
import torch

from atc_norm import norm, tsa_relabel

LOOKAHEADS = (0, 3, 6, 13)                   # = config.supported_num_lookahead_tokens (1 is not supported at inference)
LA_WEIGHTS = (0.35, 0.15, 0.35, 0.15)        # emphasise 80 ms and 560 ms deployment points
EN_ONLY = os.environ.get('TSA_EN_ONLY', '0') == '1'
CZ_GREET = {'ahoj', 'hoy', 'dobry', 'dobre', 'den', 'vecer', 'hezky', 'diky', 'shledanou', 'nashledanou', 'cau', 'dekuji'}
GAIN_DB = tuple(float(x) for x in os.environ.get('TSA_GAIN_DB', '-42,-12').split(','))
SR = 16000
QC_MAX_WER = float(os.environ.get('QC_MAX_WER', '0.35'))
QC_MAX_WER_ACCENT = float(os.environ.get('QC_MAX_WER_ACCENT', '0.6'))   # L1-accented rows: the stock model misreads them more


# ----------------------------------------------------------------------------------------------- data
def read_manifest(spec):
    """'path_or_glob[:weight]' -> (rows, weight, pattern). Globs let training follow a corpus still being generated."""
    import glob as _glob
    path, _, w = spec.partition(':')
    rows = []
    for fp in sorted(_glob.glob(path)):
        with open(fp, encoding='utf-8') as f:
            for l in f:
                if l.strip():
                    try:
                        r = json.loads(l)
                    except json.JSONDecodeError:      # shard line being written right now
                        continue
                    r['text'] = tsa_relabel(norm(r['text']))
                    qc_max = QC_MAX_WER_ACCENT if r.get('accent') else QC_MAX_WER
                    if r.get('qc_wer') is not None and r['qc_wer'] > qc_max:   # TTS round-trip failed
                        continue
                    if EN_ONLY and r.get('target_lang', 'en-US') != 'en-US':
                        continue
                    if r.get('target_lang', 'en-US') == 'en-US' and CZ_GREET.intersection(r['text'].split()):
                        continue      # Czech word left after tsa_relabel stripped the greetings: unknown convention, skip
                    if r['text'] and 0.4 <= r['duration'] <= 25:
                        rows.append(r)
    return rows, float(w or 1.0), spec


def _load(path):
    info = sf.info(path)
    if not (0 < info.frames < 30 * info.samplerate):
        raise ValueError(f'bad audio file {path}')
    y, sr = sf.read(path, dtype='float32')
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR:
        import soxr
        y = soxr.resample(y, sr, SR).astype(np.float32)
    return y


class MixDataset(torch.utils.data.IterableDataset):
    """Infinite weighted mixture of manifests with on-the-fly radio + long-form concatenation."""

    def __init__(self, sources, p_fly=0.5, p_concat=0.25, p_clip=0.0, max_dur=20.0, styles=('atco2', 'uwb', 'wild'),
                 style_w=(0.4, 0.4, 0.2), seed=0, p_speed=0.5, speed=(0.95, 1.15), label_engines=False, p_voice=0.0,
                 voice_corr=0.0, p_vq=0.0, p_art=0.0, pairs=None, p_human=0.0):
        self.sources = sources            # list of (rows, weight, spec)
        self.pairs, self.p_human = pairs or [], p_human   # (human row, TTS twin row) for --adv-human
        self.p_fly, self.p_concat, self.max_dur = p_fly, p_concat, max_dur
        self.p_clip = p_clip
        self.styles, self.style_w = styles, np.array(style_w) / np.sum(style_w)
        self.seed = seed
        self.p_speed, self.speed = p_speed, speed
        self.label_engines = label_engines
        self.p_voice = p_voice
        self.voice_corr, self.p_vq, self.p_art = voice_corr, p_vq, p_art

    def _one(self, rng, chans, source, prev, prev_engine):
        for _ in range(20):            # skip unreadable / corrupted files instead of killing the worker
            try:
                y, r, info = self._one_raw(rng, chans, self.sources[source][0], prev)
            except Exception:
                continue
            engine = source
            if self.label_engines:
                # radio4 can mix in the previous utterance, which may itself already be mixed.
                if (not r['text'].strip() or r.get('noise_only') or r.get('role') == 'noise'
                        or (info and info.get('crosstalk') and prev_engine != source)):
                    engine = -1
            return y, r, engine
        raise RuntimeError('20 consecutive unreadable samples')

    def _one_raw(self, rng, chans, src_rows, prev):
        r = src_rows[int(rng.integers(len(src_rows)))]
        clean = r.get('clean')
        info = None
        if clean and (r.get('always_fly') or rng.random() < self.p_fly) and os.path.exists(clean):
            y = voice_perturb(_load(clean), rng, self.p_voice, corr=self.voice_corr)
            y = ptt_clip(voice_quality(y, rng, self.p_vq), rng, self.p_clip)
            st = self.styles[int(rng.choice(len(self.styles), p=self.style_w))]
            try:
                y, info = chans[st](y, rng, role=r.get('role', 'pilot'), interferer=prev)
            except Exception:
                y = _load(r['audio_filepath'])
        else:
            y = _load(r['audio_filepath'])
        y = radio_artifacts(np.asarray(y, np.float32), rng, self.p_art, prev)
        if rng.random() < self.p_speed:   # speed perturbation (also shifts pitch); real ATC is faster than the TTS
            import soxr
            f = rng.uniform(*self.speed)
            y = soxr.resample(y, SR * f, SR).astype(np.float32)
        return set_level(y, rng), r, info

    def _pair(self, rng, chans):
        """A real clip and its TTS twin (same sentence), through the SAME augmentation chain as the ATC TTS,
        unlabelled for ASR: 'dom' 1 = human, 0 = TTS. Only the human-vs-TTS adversary sees them."""
        for _ in range(5):
            hum, tw = self.pairs[int(rng.integers(len(self.pairs)))]
            try:
                ys = [self._one_raw(rng, chans, [r], None)[0] for r in (hum, tw)]
            except Exception:
                continue
            return [{'audio': y, 'text': '', 'lang': 'en-US', 'dom': d} for y, d in zip(ys, (1, 0))]
        return []

    def __iter__(self):
        from tsa import radio4 as R4
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi else 0
        rng = np.random.default_rng(self.seed * 9973 + wid + int(time.time()) % 100000)
        chans = {s: R4.Channel(style=s) for s in self.styles}
        wfn = lambda: (lambda v: v / v.sum())(np.array([w if rows else 0.0 for rows, w, _ in self.sources], dtype=np.float64))
        ws = wfn()                         # sources still empty (being generated / transferred) get weight 0
        prev = None
        prev_engine = -1
        n_out = 0
        while True:
            n_out += 1
            if n_out % 3000 == 0:          # pick up utterances generated since the last read
                self.sources = [read_manifest(sp) for _, _, sp in self.sources]
                ws = wfn()
            if self.pairs and rng.random() < self.p_human:
                yield from self._pair(rng, chans)
                continue
            source = int(rng.choice(len(self.sources), p=ws))
            y, r, engine = self._one(rng, chans, source, prev, prev_engine)
            texts, lang = [r['text']], r.get('target_lang', 'en-US')
            if rng.random() < self.p_concat:
                for _ in range(int(rng.integers(1, 4))):
                    y2, r2, engine2 = self._one(rng, chans, source, prev, prev_engine)
                    if r2.get('target_lang', 'en-US') != lang:
                        continue
                    gap = np.zeros(int(rng.uniform(0.15, 1.2) * SR), np.float32)
                    gap += rng.standard_normal(len(gap)).astype(np.float32) * 10 ** (rng.uniform(-70, -45) / 20)
                    if (len(y) + len(gap) + len(y2)) / SR > self.max_dur:
                        break
                    y = np.concatenate([y, gap, y2])
                    texts.append(r2['text'])
                    if self.label_engines and engine2 != engine:
                        engine = -1
            prev = y if len(y) < 12 * SR else None
            item = {'audio': y, 'text': ' '.join(texts), 'lang': lang}
            if self.label_engines:
                item['engine'] = engine
                prev_engine = engine
            yield item


def set_level(y, rng):
    """Random speech level. The Nemotron front-end has NO feature normalisation, so input gain shifts every
    log-mel additively (0.23 nat per dB); real UWB-ATCC sits ~15 dB below peak-normalised audio. Train on a
    wide uniform range of active-speech RMS instead of a fixed peak of 0.9."""
    env = np.convolve(y * y, np.ones(400) / 400, mode='same')
    act = env[env > 0.05 * env.max()] if env.max() > 0 else env
    rms = float(np.sqrt(act.mean() + 1e-12))
    g = 10 ** (rng.uniform(*GAIN_DB) / 20) / (rms + 1e-9)
    y = y * g
    pk = np.abs(y).max()
    return (y / pk * 0.99 if pk > 0.99 else y).astype(np.float32)


def run_guarded(fn, timeout):
    """Run fn() -> 1-D array in a forked child and return its result as float64, or None if it fails or runs
    past `timeout` seconds (the child is then killed). Praat's 'Change gender' can spin forever inside C code on
    some clips, where no Python-level timeout can interrupt it; a stuck call froze a DataLoader worker and with
    it the whole run. Without fork (Windows) fn runs in-process."""
    if not hasattr(os, 'fork'):
        return np.asarray(fn(), np.float64)
    import select
    r, w = os.pipe()
    try:
        pid = os.fork()
    except OSError:                                # no fork under memory/process pressure: skip this clip
        os.close(r)
        os.close(w)
        return None
    if pid == 0:                                   # child: compute, write raw float64 bytes, exit without cleanup
        code = 1
        try:
            os.close(r)
            buf = np.ascontiguousarray(fn(), np.float64).tobytes()
            view = memoryview(buf)
            while view:
                view = view[os.write(w, view):]
            code = 0
        finally:
            os._exit(code)
    os.close(w)
    chunks, deadline, ok = [], time.monotonic() + timeout, False
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([r], [], [], left)[0]:
                break                              # timed out
            chunk = os.read(r, 1 << 20)
            if not chunk:
                ok = True                          # EOF: child closed the pipe
                break
            chunks.append(chunk)
    finally:
        os.close(r)
        if not ok:
            try:
                os.kill(pid, 9)
            except ProcessLookupError:
                pass
        _, status = os.waitpid(pid, 0)
    if not ok or status != 0:
        return None
    return np.frombuffer(b''.join(chunks), np.float64)


def voice_params(rng, corr=0.0, formant=(0.84, 1.2), pitch=(85.0, 270.0), prange=(0.6, 1.6)):
    """Draw (formant ratio, pitch median Hz, pitch-range factor) for 'Change gender'. With probability `corr` the
    pitch follows the formant shift as in real speakers (a shorter vocal tract goes with a higher voice:
    log f0 = log 140 + 2 log fr + N(0, 0.25)); otherwise pitch and formants are independent, which also yields
    unusual voices. Pitch is kept inside `pitch` either way."""
    fr = float(np.exp(rng.uniform(np.log(formant[0]), np.log(formant[1]))))
    if rng.random() < corr:
        f0 = float(np.clip(np.exp(np.log(140.0) + 2.0 * np.log(fr) + rng.normal(0.0, 0.25)), *pitch))
    else:
        f0 = float(np.exp(rng.uniform(np.log(pitch[0]), np.log(pitch[1]))))
    return fr, f0, float(rng.uniform(*prange))


def voice_perturb(y, rng, p, corr=0.0, formant=(0.84, 1.2), pitch=(85.0, 270.0), prange=(0.6, 1.6)):
    """Speaker perturbation of the clean voice (NANSY-style), before the radio channel: Praat 'Change gender'
    (PSOLA, ~120x real time) with a random formant shift (vocal-tract length), a random absolute pitch median
    covering male and female voices, and a random pitch-range factor (flat vs. lively intonation). The TTS
    engines have few distinct speakers; this pushes the encoder to ignore who is speaking."""
    if p <= 0 or rng.random() >= p or len(y) < SR // 4:
        return y
    try:
        import parselmouth
        from parselmouth.praat import call
    except ImportError:
        return y
    try:
        fr, f0, pr = voice_params(rng, corr, formant, pitch, prange)

        def change():
            snd = parselmouth.Sound(np.asarray(y, np.float64), SR)
            return call(snd, 'Change gender', 75, 600, fr, f0, pr, 1.0).values[0]
        out = run_guarded(change, timeout=2.0 + 0.5 * len(y) / SR)
        if out is None or len(out) != len(y) or not np.all(np.isfinite(out)):
            return y
        peak = float(np.max(np.abs(out))) or 1.0
        return (out / max(peak, 1.0)).astype(np.float32)
    except Exception:
        return y


def _band_noise(n, rng, lo=300.0, hi=3800.0):
    """Unit-variance Gaussian noise limited to [lo, hi] Hz (FFT mask)."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / SR)
    spec[(f < lo) | (f > hi)] = 0.0
    x = np.fft.irfft(spec, n)
    return x / (x.std() + 1e-9)


def voice_quality(y, rng, p, mnru=(12.0, 26.0), tremor=(0.004, 0.02), drift_db=(4.0, 10.0)):
    """Voice-quality perturbations of the clean voice that formant/pitch shifting leaves alone, applied before
    the radio channel. Neural TTS keeps very clean harmonics and an even loudness that real pilots never have:
    - MNRU (ITU-T P.810): speech-correlated noise y * (1 + 10^(-Q/20) * n), Q in `mnru` dB, roughens harmonics;
    - tremor/jitter: a 3-9 Hz time warp that wobbles the pitch by `tremor` (relative), the length is unchanged;
    - loudness drift: a slow 0.3-1.5 Hz gain swing of `drift_db` peak to peak (head turns, mic distance).
    Each part is drawn independently (0.45 / 0.4 / 0.5) once the clip is selected with probability p."""
    if p <= 0 or rng.random() >= p or len(y) < SR // 4:
        return y
    y0, y = y, np.asarray(y, np.float64)
    n = len(y)
    t = np.arange(n) / SR
    if rng.random() < 0.4:
        f, depth, phi = rng.uniform(3.0, 9.0), rng.uniform(*tremor), rng.uniform(0, 2 * np.pi)
        pos = t * SR + depth * SR / (2 * np.pi * f) * (np.cos(phi) - np.cos(2 * np.pi * f * t + phi))
        y = np.interp(np.clip(pos, 0, n - 1), np.arange(n), y)
    if rng.random() < 0.45:
        y = y * (1.0 + 10 ** (-rng.uniform(*mnru) / 20) * _band_noise(n, rng))
    if rng.random() < 0.5:
        a = rng.uniform(*drift_db) / 2
        y = y * 10 ** (a * np.sin(2 * np.pi * rng.uniform(0.3, 1.5) * t + rng.uniform(0, 2 * np.pi)) / 20)
    if not np.all(np.isfinite(y)):
        return y0
    peak = float(np.max(np.abs(y))) or 1.0
    return (y / max(peak, 1.0)).astype(np.float32)


def prune_evals(out, keep):
    """Delete all but the `keep` most recent stepN checkpoint dirs in `out` (best/ and last/ are never touched)."""
    if keep <= 0:
        return []
    steps = sorted((int(d[4:]), d) for d in os.listdir(out)
                   if d.startswith('step') and d[4:].isdigit() and os.path.isdir(os.path.join(out, d)))
    gone = [d for _, d in steps[:-keep]]
    for d in gone:
        shutil.rmtree(os.path.join(out, d), ignore_errors=True)
    return gone


def stop_loader(dl):
    """Shut down a DataLoader's persistent workers; a worker hung in C code is terminated."""
    itr = getattr(dl, '_iterator', None)
    if itr is not None:
        try:
            itr._shutdown_workers()
        except Exception:
            pass
        for w in getattr(itr, '_workers', []):
            if w.is_alive():
                w.kill()
        dl._iterator = None


def radio_artifacts(y, rng, p, other=None):
    """Receiver/radio artifacts added after the channel, beyond the calibrated radio4 mix: real radio audio
    has more of these than the synthetic channel draws, and a model that has heard them deletes fewer words.
    - impulsive crackle: Poisson 1-15 bursts/s, 1-8 ms each, -18..-3 dB re peak (p 0.4);
    - squelch chatter: 1-3 dropouts of 20-85 ms to a -40..-25 dB floor (p 0.25);
    - background talker: another utterance at 12-25 dB below the speech, not labelled (p 0.2, needs `other`);
    - whistle: a 300-3000 Hz tone, slowly modulated, -30..-15 dB re speech RMS (p 0.15).
    The clip is selected with probability p; its length never changes."""
    if p <= 0 or rng.random() >= p or len(y) < SR // 4:
        return y
    y0, y = y, np.asarray(y, np.float64).copy()
    n = len(y)
    peak = float(np.max(np.abs(y))) or 1.0
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-9
    if rng.random() < 0.4:
        for _ in range(int(rng.poisson(rng.uniform(1, 15) * n / SR))):
            L = max(8, int(rng.uniform(0.001, 0.008) * SR))
            s0 = int(rng.integers(0, max(1, n - L)))
            y[s0:s0 + L] += rng.standard_normal(L)[:n - s0] * np.hanning(L)[:n - s0] * peak * 10 ** (rng.uniform(-18, -3) / 20)
    if rng.random() < 0.25:
        for _ in range(int(rng.integers(1, 4))):
            L = int(rng.uniform(0.02, 0.085) * SR)
            s0 = int(rng.integers(0, max(1, n - L)))
            seg = slice(s0, min(n, s0 + L))
            y[seg] = rng.standard_normal(seg.stop - seg.start) * rms * 10 ** (rng.uniform(-40, -25) / 20)
    if other is not None and len(other) > SR // 4 and rng.random() < 0.2:
        o = np.asarray(other, np.float64)
        o = np.tile(o, int(np.ceil(n / len(o))) + 1)
        st = int(rng.integers(0, len(o) - n + 1))
        o = o[st:st + n]
        o_rms = float(np.sqrt(np.mean(o ** 2))) + 1e-9
        y += o / o_rms * rms * 10 ** (-rng.uniform(12, 25) / 20)
    if rng.random() < 0.15:
        t = np.arange(n) / SR
        am = 1.0 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.2, 2.0) * t + rng.uniform(0, 2 * np.pi))
        y += np.sin(2 * np.pi * rng.uniform(300, 3000) * t + rng.uniform(0, 2 * np.pi)) * am * rms * 10 ** (rng.uniform(-30, -15) / 20)
    if not np.all(np.isfinite(y)):
        return y0
    pk = float(np.max(np.abs(y))) or 1.0
    return (y / max(pk, 1.0)).astype(np.float32)


def ptt_clip(y, rng, p):
    """Push-to-talk clipping: the speaker starts talking before keying the mike (or releases it early),
    so the first/last phoneme is cut while the label keeps the whole word ('praha' heard as 'raha')."""
    if p <= 0 or len(y) < SR:
        return y
    env = np.convolve(np.abs(y), np.ones(160) / 160, mode='same')
    act = np.flatnonzero(env > 0.08 * (env.max() + 1e-9))
    if len(act) < SR // 4:
        return y
    if rng.random() < p:
        y = y[min(act[0] + int(rng.uniform(0.02, 0.15) * SR), len(y) - SR // 2):]
        act = act - (len(env) - len(y))
    if rng.random() < p * 0.5 and len(act) and act[-1] > SR // 2:
        y = y[:max(act[-1] - int(rng.uniform(0.02, 0.10) * SR), SR // 2)]
    return y


def batches(ds_iter, max_batch_sec, pool=256):
    """Pull `pool` items, sort by length, cut into duration-capped batches (cost ~ padded seconds)."""
    buf = []
    for it in ds_iter:
        buf.append(it)
        if len(buf) < pool:
            continue
        buf.sort(key=lambda x: len(x['audio']))
        out, cur = [], []
        for x in buf:
            if cur and (len(cur) + 1) * len(x['audio']) / SR > max_batch_sec:
                out.append(cur)
                cur = []
            cur.append(x)
        if cur:
            out.append(cur)
        random.shuffle(out)
        for b in out:
            yield b
        buf = []


# --------------------------------------------------------------------------------------------- model
def spec_augment(feats, rng, att=None, n_freq=2, f_w=20, n_time=6, t_frac=0.04):
    """feats: (B, T, F) raw log-mels (NOT normalised: mean ~ -6). Masks are filled with the utterance's mean
    log-mel (= 'average energy'), never 0, which would be a loud band."""
    B, T, F = feats.shape
    for b in range(B):
        n = int(att[b].sum()) if att is not None else T
        fill = feats[b, :n].mean()
        for _ in range(n_freq):
            w = int(rng.integers(0, f_w + 1))
            f0 = int(rng.integers(0, max(1, F - w)))
            feats[b, :n, f0:f0 + w] = fill
        tw = max(1, int(n * t_frac))
        for _ in range(n_time):
            w = int(rng.integers(0, tw + 1))
            t0 = int(rng.integers(0, max(1, n - w)))
            feats[b, t0:t0 + w, :] = fill
    return feats


_MEL_HZ = {}


def _mel_centres(F, fmax=8000.0):
    if F not in _MEL_HZ:
        m = np.linspace(0, 2595 * np.log10(1 + fmax / 700), F + 2)[1:-1]
        _MEL_HZ[F] = 700 * (10 ** (m / 2595) - 1)
    return _MEL_HZ[F]


def voice_augment(feats, rng, att=None, p_vtlp=0.0, alpha=(0.86, 1.16), p_eq=0.0, eq_nat=0.7):
    """Speaker / microphone diversity in the log-mel domain (the encoder memorises the few TTS voices).
    VTLP: scale every formant by alpha (linear in Hz, mapped back onto the mel bins) = a new vocal tract.
    EQ: smooth random spectral tilt / resonance (3 cosine terms, +-eq_nat nats ~ +-3 dB each) = another
    handset / radio. Applied to valid frames only, before SpecAugment."""
    B, T, F = feats.shape
    hz = _mel_centres(F)
    k = np.arange(F)
    for b in range(B):
        n = int(att[b].sum()) if att is not None else T
        if rng.random() < p_vtlp:
            a = rng.uniform(*alpha)
            src = np.interp(np.minimum(hz / a, hz[-1]), hz, k)        # fractional source bin for each target bin
            i0 = np.floor(src).astype(np.int64)
            i1 = np.minimum(i0 + 1, F - 1)
            w = torch.tensor(src - i0, dtype=feats.dtype, device=feats.device)
            x = feats[b, :n]
            feats[b, :n] = x[:, i0] * (1 - w) + x[:, i1] * w
        if rng.random() < p_eq:
            c = rng.uniform(-eq_nat, eq_nat, 3)
            curve = sum(c[j] * np.cos(np.pi * (j + 1) * k / (F - 1) + rng.uniform(0, 0.5)) for j in range(3))
            feats[b, :n] += torch.tensor(curve, dtype=feats.dtype, device=feats.device)
    return feats


def tempo_augment(feats, att, rng, p=0.0, rate=(1.0, 1.45), vary=0.0):
    """Pitch-preserving tempo change on the log-mel frame axis (linear interpolation, 10 ms frames).
    Real ATC speech runs ~4.8 words/s of active speech vs ~3.9 for our TTS (run6 autopsy: speaking rate is
    the strongest synthetic-vs-real cue); waveform speed perturbation also shifts pitch/formants, this does not.
    Shortened utterances get zero (= masked) padding and a shorter attention mask.
    vary > 0: the local rate drifts inside the utterance, exp(vary * smooth noise) around the mean (0.5-2 s
    cycles): real speakers rush digit runs and slow down on callsigns, a TTS reads at one constant pace."""
    if p <= 0:
        return feats, att
    B, T, F = feats.shape
    att = att.clone()
    for b in range(B):
        if rng.random() >= p:
            continue
        n = int(att[b].sum())
        r = rng.uniform(*rate)
        m = max(8, int(round(n / r)))
        if m >= n:
            continue
        if vary > 0:
            t = torch.arange(m, device=feats.device, dtype=torch.float32)
            noise = sum(torch.cos(2 * math.pi * t / rng.uniform(50, 200) + rng.uniform(0, 2 * math.pi)) for _ in range(3))
            loc = torch.exp(vary * noise / math.sqrt(1.5))
            src = torch.cumsum(loc, 0) - loc[0]
            src = src / src[-1].clamp(min=1e-6) * (n - 1)
        else:
            src = torch.linspace(0, n - 1, m, device=feats.device)
        i0 = src.floor().long()
        i1 = torch.clamp(i0 + 1, max=n - 1)
        w = (src - i0).unsqueeze(1).to(feats.dtype)
        x = feats[b, :n]
        feats[b, :m] = x[i0] * (1 - w) + x[i1] * w
        feats[b, m:] = 0
        att[b, m:] = 0
    return feats, att


_SP = {}


def sp_tokenizer(model_id):
    """The model was trained with NeMo's SentencePiece segmentation; the HF tokenizer segments differently
    ('Delta' -> _D|el|ta vs _De|l|ta), which makes teacher-forced targets ~uniform (10 nats/token). Use the
    original .model (ids are identical to the HF vocab, so HF decoding stays valid)."""
    import glob
    import tarfile
    import sentencepiece as spm
    if model_id in _SP:
        return _SP[model_id]
    local = os.path.join(model_id, 'tokenizer.model') if os.path.isdir(model_id) else None
    if not (local and os.path.exists(local)):
        cache = os.path.expanduser('~/.cache/nemotron_sp')
        local = os.path.join(cache, model_id.replace('/', '__') + '.model')
        if not os.path.exists(local):
            from huggingface_hub import hf_hub_download, list_repo_files
            nemo = [f for f in list_repo_files(model_id) if f.endswith('.nemo')][0]
            p = hf_hub_download(model_id, nemo)
            os.makedirs(cache, exist_ok=True)
            with tarfile.open(p) as tf:
                m = [x for x in tf.getmembers() if x.name.endswith('tokenizer.model')][0]
                with open(local, 'wb') as f:
                    f.write(tf.extractfile(m).read())
    _SP[model_id] = spm.SentencePieceProcessor(model_file=local)
    _SP[model_id + '#path'] = local
    return _SP[model_id]


def _sp_file(model_id):
    sp_tokenizer(model_id)
    return _SP[model_id + '#path']


def load_twin_pairs(human_spec, twins_spec):
    """(human row, TTS twin row) joined on the twin's 'twin_of'; rows whose audio is missing are dropped."""
    import glob as _glob

    def rows(spec):
        out = []
        for pat in [x for x in spec.split(',') if x.strip()]:
            for fn in sorted(_glob.glob(pat.strip())):
                with open(fn, encoding='utf-8') as f:
                    out += [json.loads(l) for l in f if l.strip()]
        return out
    human = {r['uid']: r for r in rows(human_spec) if os.path.exists(r.get('clean') or r['audio_filepath'])}
    return [(human[t['twin_of']], t) for t in rows(twins_spec)
            if t.get('twin_of') in human and os.path.exists(t.get('clean') or t['audio_filepath'])]


def adv_lambda(step, steps, strength, warm):
    """DANN schedule. A zero warm fraction applies full reversal immediately."""
    if warm == 0:
        return strength
    p = min(1.0, step / (warm * steps))
    return strength * (2 / (1 + math.exp(-10 * p)) - 1)


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.scale * grad, None


def masked_mean_std(h, mask):
    """Pool (B,T,D) in fp32. The centered L2 norm gives population std with finite gradients at zero."""
    pad = ~mask.bool().unsqueeze(-1)
    count = mask.sum(1, keepdim=True).float().clamp_min(1)
    x = h.float().masked_fill(pad, 0)
    mean = x.sum(1) / count
    centered = (x - mean.unsqueeze(1)).masked_fill(pad, 0)
    std = torch.linalg.vector_norm(centered, dim=1) / count.sqrt()
    return torch.cat((mean, std), dim=-1)


class EngineHead(torch.nn.Module):
    def __init__(self, dim, hidden, n_specs):
        super().__init__()
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(2 * dim, hidden), torch.nn.ReLU(), torch.nn.Dropout(0.1),
            torch.nn.Linear(hidden, n_specs))

    def forward(self, h, mask, scale):
        pooled = masked_mean_std(h, mask)
        return self.classifier(GradientReversal.apply(pooled, scale))


def engine_loss(logits, labels):
    """Mean CE and detached (CE sum, correct, labelled) for example-weighted interval logging."""
    count = (labels != -1).sum()
    total = torch.nn.functional.cross_entropy(logits.float(), labels, ignore_index=-1, reduction='sum')
    correct = (logits.detach().argmax(-1) == labels).sum()
    # A mean reduction inside cross_entropy would yield NaN on an all-ignored batch.
    return total / count.clamp_min(1), torch.stack((total.detach(), correct, count))


def rnnt_step(model, processor, sp, batch, lookahead, device, rng, joint_chunk=24, specaug=True,
              max_tok_loss=15.0, bad_log=None, p_vtlp=0.0, p_eq=0.0, p_tempo=0.0, tempo=(1.0, 1.45), tempo_vary=0.0, spec_fw=20,
              fastemit=0.0, adv_head=None, adv_scale=0.0, adv_stats=None):
    from rnnt_loss import chunked_joint_log_probs, rnnt_loss_from_log_probs
    blank = model.config.blank_token_id
    wavs = [b['audio'] for b in batch]
    inp = processor(wavs, sampling_rate=SR, language=[b['lang'] for b in batch], return_tensors='pt')
    feats = inp['input_features'].to(device)
    att = inp['attention_mask'].to(device)
    if specaug:
        feats, att = tempo_augment(feats, att, rng, p_tempo, tempo, tempo_vary)
        if p_vtlp > 0 or p_eq > 0:
            feats = voice_augment(feats, rng, att, p_vtlp=p_vtlp, p_eq=p_eq)
        feats = spec_augment(feats, rng, att, f_w=spec_fw)
    prompt_ids = inp['prompt_ids'].to(device)
    # Twin items (--adv-human) carry 'dom' and no transcript: encoder + adversary only, never the RNN-T loss.
    asr = [i for i, b in enumerate(batch) if 'dom' not in b]
    sub = [batch[i] for i in asr]
    labels = [sp.encode(b['text']) for b in sub]
    U = max((len(l) for l in labels), default=0)
    lab = torch.full((len(sub), U), blank, dtype=torch.long)
    for i, l in enumerate(labels):
        lab[i, :len(l)] = torch.tensor(l)
    lab = lab.to(device)
    lab_len = torch.tensor([len(l) for l in labels], device=device, dtype=torch.long)

    with torch.autocast('cuda', dtype=torch.bfloat16):
        enc = model.get_audio_features(input_features=feats, attention_mask=att, num_lookahead_tokens=lookahead,
                                       prompt_ids=prompt_ids)
        h = enc.pooler_output                                   # (B, T, D)
        T_len = enc.attention_mask.sum(-1) if getattr(enc, 'attention_mask', None) is not None else None
    if T_len is None:  # fall back to subsampling arithmetic
        T_len = torch.ceil(att.sum(-1).float() / (att.shape[1] / h.shape[1])).long().clamp(max=h.shape[1])
    h = h[:, :int(T_len.max())]
    loss = None
    keep = torch.zeros(len(batch), dtype=torch.bool, device=device)
    if sub:
        idx = torch.tensor(asr, device=device)
        h_a, T_a = (h, T_len) if len(sub) == len(batch) else (h[idx], T_len[idx])
        h_a = h_a[:, :int(T_a.max())]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            dec_in = torch.cat([torch.full((len(sub), 1), blank, dtype=torch.long, device=device), lab], 1)
            g = model.decoder(dec_in)                           # (B, U+1, D)
        # time slice sized so one (B, t, U+1, V) slice stays ~1.2 GB in bf16+fp32
        V = model.joint.head.out_features
        t_chunk = max(1, min(joint_chunk, int(1.2e9 / (len(sub) * (U + 1) * V * 6))))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            blank_lp, emit_lp = chunked_joint_log_probs(model.joint, h_a, g, lab, blank, t_chunk=t_chunk)
        if fastemit > 0:
            # FastEmit (Yu et al. 2021): same loss value, label-emission gradients scaled by (1 + lambda). Trained on always-
            # intelligible synthetic audio, the low-latency model learns to emit only when sure and deletes words on real
            # radio (run14: empty outputs at 80 ms 27 -> 39 / 800 while synthetic WER kept improving).
            emit_lp = emit_lp * (1 + fastemit) - emit_lp.detach() * fastemit
        losses = rnnt_loss_from_log_probs(blank_lp, emit_lp, T_a, lab_len)
        per_tok = losses.detach() / lab_len.float()
        keep_a = per_tok < max_tok_loss                         # drop broken samples (e.g. PTT cut swallowed the words)
        keep[idx] = keep_a
        if bad_log is not None and (~keep_a).any():
            for i in torch.nonzero(~keep_a).flatten().tolist():
                bad_log.write(json.dumps({'per_tok': round(float(per_tok[i]), 2), 'dur': round(len(sub[i]['audio']) / SR, 2),
                                          'T': int(T_a[i]), 'U': int(lab_len[i]), 'la': lookahead, 'text': sub[i]['text']}) + '\n')
            bad_log.flush()
        if keep_a.any():
            loss = losses[keep_a].sum() / lab_len[keep_a].sum().float()    # mean_volume (NeMo/Parakeet convention)
    n_bad = len(sub) - int(keep.sum())
    if adv_head is not None:
        mask = getattr(enc, 'attention_mask', None)
        if mask is None:
            mask = torch.arange(h.shape[1], device=device)[None, :] < T_len[:, None]
        tgt = torch.tensor([b['dom'] if 'dom' in b else (b.get('engine', -1) if b['text'].strip() else -1)
                            for b in batch], device=device)
        is_dom = torch.tensor(['dom' in b for b in batch], device=device)
        tgt.masked_fill_(~(keep | is_dom), -1)
        if (tgt != -1).any():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = adv_head(h, mask[:, :h.shape[1]], adv_scale)
            ce, stats = engine_loss(logits, tgt)
            if adv_stats is not None:
                adv_stats.copy_(stats)
            loss = ce if loss is None else loss + ce  # only the gradient into the encoder is scaled and reversed
        elif adv_stats is not None:
            adv_stats.zero_()
    if loss is None:
        return float('nan'), n_bad
    loss.backward()
    return float(loss.detach()), n_bad


# ---------------------------------------------------------------------------------------------- dev
def load_dev_uwb_train(n, seed=11):
    """Fixed subset of the UWB-ATCC TRAIN split (never the test split) for checkpoint selection."""
    import pandas as pd
    from huggingface_hub import hf_hub_download
    p = hf_hub_download('Jzuluaga/uwb_atcc', 'data/train-00000-of-00002-4a9602acfde9f517.parquet', repo_type='dataset')
    df = pd.read_parquet(p).sample(n, random_state=seed)
    items = []
    for _, row in df.iterrows():
        y, sr = sf.read(io.BytesIO(row['audio']['bytes']), dtype='float32')
        if sr != SR:
            import soxr
            y = soxr.resample(y, sr, SR).astype(np.float32)
        ref = norm(row['text'])
        if ref:
            items.append({'id': str(row['id']), 'audio': y, 'ref': ref})
    return items


def load_dev_pooled(n, seeds='11'):
    """Union of several UWB-train dev subsets (comma list of seeds), duplicates removed: selecting checkpoints on
    one 800-clip subset over-fits it (selection bias), two pooled subsets are steadier."""
    items, seen = [], set()
    for s in (int(x) for x in str(seeds).split(',') if x.strip()):
        for it in load_dev_uwb_train(n, seed=s):
            if it['id'] not in seen:
                seen.add(it['id'])
                items.append(it)
    return items


def load_dev_atcosim(n, seed=21):
    """n ATCOSIM TRAIN clips (real non-native controllers, headset) through a fixed random radio channel. Used only to
    select checkpoints and decoding settings, never in --train: with UWB alone the selection favours one radio."""
    import pandas as pd
    import soxr
    from huggingface_hub import HfApi, hf_hub_download
    from tsa import radio4 as R4
    repo = 'Jzuluaga/atcosim_corpus'
    shards = sorted(x for x in HfApi().list_repo_files(repo, repo_type='dataset') if x.startswith('data/train-'))
    df = pd.read_parquet(hf_hub_download(repo, shards[0], repo_type='dataset'))
    df = df.sample(min(n, len(df)), random_state=seed)
    rng = np.random.default_rng(seed)
    chans = [R4.Channel(style=s) for s in ('atco2', 'uwb', 'wild')]
    items = []
    for _, row in df.iterrows():
        y, sr = sf.read(io.BytesIO(row['audio']['bytes']), dtype='float32')
        if sr != SR:
            y = soxr.resample(y, sr, SR).astype(np.float32)
        ref = norm(row['text'])
        if ref and len(y) > 0.4 * SR:
            y, _ = chans[int(rng.integers(3))](y, rng, role='atco')
            items.append({'id': f"atcosim_{row['id']}", 'audio': set_level(np.asarray(y, np.float32), rng), 'ref': ref, 'src': 'atcosim'})
    return items


def load_dev_tartan(n):
    """Human-reviewed TartanAviation utterances (real US tower and pilots). Their days are never in the training pool."""
    import tartan_corpus
    items = [{'id': r['id'], 'audio': r['audio'], 'ref': norm(r['text']), 'src': 'tartan'} for r in tartan_corpus.load_reviewed()]
    return [i for i in items if i['ref'] and len(i['audio']) > 0.4 * SR][:n]


def load_dev_multi(n_uwb, seeds='11', n_atcosim=0, n_tartan=0):
    """Dev clips of several radios; every item carries its source ('src') for macro_wer."""
    items = [dict(it, src='uwb') for it in load_dev_pooled(n_uwb, seeds)] if n_uwb else []
    items += load_dev_atcosim(n_atcosim) if n_atcosim else []
    return items + (load_dev_tartan(n_tartan) if n_tartan else [])


def macro_wer(items, hyps):
    """(mean of the WER of each source, {source: WER}): every radio weighs the same whatever its number of clips."""
    import eval_asr as E
    by = {}
    for it, h in zip(items, hyps, strict=True):
        by.setdefault(it.get('src', 'uwb'), []).append((it, h))
    d = {s: E.score([it for it, _ in v], [h for _, h in v])[0]['wer_pct'] for s, v in by.items()}
    return round(sum(d.values()) / len(d), 3), d


def dev_eval(model, processor, items, lookaheads=(0, 6), dump=None):
    """WER per lookahead, averaged over the sources; dump=path also writes every hypothesis (regression analysis)."""
    import eval_asr as E
    model.eval()
    out, rows = {}, {it['id']: {'id': it['id'], 'ref': it['ref'], 'dur': round(len(it['audio']) / SR, 2)} for it in items}
    for la in lookaheads:
        hyps = E.transcribe(model, processor, [it['audio'] for it in items], la, 'en-US', 32)
        out[la], per = macro_wer(items, hyps)
        if len(per) > 1:
            print(f'  dev lookahead {la}: {per}', flush=True)
        for it, h in zip(items, hyps):
            rows[it['id']][f'hyp{la}'] = norm(h)
    model.train()
    if dump:
        with open(dump, 'w', encoding='utf-8') as f:
            for r in rows.values():
                f.write(json.dumps(r) + '\n')
    return out


def load_dev_synth(spec, n, seed=123):
    """Held-out synthetic dev: n clean TTS rows rendered once through a fixed random radio channel (atco2/uwb/wild).
    Real-dev WER rising while this keeps falling = the encoder specialising on synthetic audio."""
    from tsa import radio4 as R4
    rows, _, _ = read_manifest(spec)
    rng = np.random.default_rng(seed)
    rows = [rows[i] for i in rng.permutation(len(rows))[:n]]
    chans = {s: R4.Channel(style=s) for s in ('atco2', 'uwb', 'wild')}
    items = []
    for r in rows:
        y = _load(r.get('clean') or r['audio_filepath'])
        st = ('atco2', 'uwb', 'wild')[int(rng.integers(3))]
        try:
            y, _ = chans[st](y, rng, role=r.get('role', 'pilot'))
        except Exception:
            pass
        items.append({'id': r.get('uid', str(len(items))), 'audio': set_level(np.asarray(y, np.float32), rng), 'ref': r['text']})
    return items


# --------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='nvidia/nemotron-3.5-asr-streaming-0.6b')
    ap.add_argument('--train', required=True, help='comma list of manifest.jsonl[:weight]')
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--lr', type=float, default=3e-5)
    ap.add_argument('--warmup', type=int, default=500)
    ap.add_argument('--wd', type=float, default=1e-3)
    ap.add_argument('--batch-sec', type=float, default=240.0, help='padded audio seconds per optimizer step')
    ap.add_argument('--joint-chunk', type=int, default=24, help='encoder frames per checkpointed joint slice')
    ap.add_argument('--p-fly', type=float, default=0.5)
    ap.add_argument('--p-clip', type=float, default=0.0, help='push-to-talk onset/offset clipping prob (clean renders)')
    ap.add_argument('--p-concat', type=float, default=0.25)
    ap.add_argument('--max-dur', type=float, default=20.0)
    ap.add_argument('--p-voice', type=float, default=0.0,
                    help='prob. of Praat speaker perturbation (formant shift, pitch median, pitch range) on the clean voice')
    ap.add_argument('--voice-corr', type=float, default=0.0,
                    help='share of --p-voice draws whose pitch follows the formant shift (natural voices); rest independent')
    ap.add_argument('--p-art', type=float, default=0.0,
                    help='prob. of extra radio artifacts after the channel: crackle, squelch dropouts, background talker, whistle')
    ap.add_argument('--style-w', default='0.4,0.4,0.2', help='on-the-fly channel style weights atco2,uwb,wild')
    ap.add_argument('--dev-seeds', default='11', help='comma list of UWB-train dev subsets, pooled (e.g. 11,12)')
    ap.add_argument('--llrd', type=float, default=1.0,
                    help='layer-wise lr decay: encoder layer i gets lr * llrd^(L-1-i) (e.g. 0.9; 1 = off)')
    ap.add_argument('--p-vq', type=float, default=0.0,
                    help='prob. of voice-quality perturbation on the clean voice: MNRU roughness, pitch tremor, loudness drift')
    ap.add_argument('--p-vtlp', type=float, default=0.0, help='vocal-tract length (formant) warp prob, log-mel domain')
    ap.add_argument('--p-tempo', type=float, default=0.0, help='pitch-preserving speed-up prob (log-mel frame axis)')
    ap.add_argument('--tempo-max', type=float, default=1.45)
    ap.add_argument('--tempo-vary', type=float, default=0.0, help='log-std of the within-utterance rate drift (0 = constant)')
    ap.add_argument('--p-eq', type=float, default=0.0, help='random smooth spectral EQ prob, log-mel domain')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--freeze-pre', action='store_true', help='freeze the conv subsampling front-end')
    ap.add_argument('--freeze-layers', type=int, default=0, help='freeze encoder layers 0..N-1')
    ap.add_argument('--dev-uwb-train', type=int, default=400)
    ap.add_argument('--dev-atcosim', type=int, default=0, help='ATCOSIM-train clips added to the dev set (macro-average over radios)')
    ap.add_argument('--dev-tartan', type=int, default=0, help='human-reviewed TartanAviation clips added to the dev set (max)')
    ap.add_argument('--eval-every', type=int, default=1000)
    ap.add_argument('--log-every', type=int, default=50)
    ap.add_argument('--opt', choices=['adamw', 'muon'], default='muon')
    ap.add_argument('--muon-lr-mult', type=float, default=3.0)
    ap.add_argument('--lr-norm-mult', type=float, default=0.2)
    ap.add_argument('--lr-proj-mult', type=float, default=0.2)
    ap.add_argument('--lr-dec', type=float, default=5e-6)
    ap.add_argument('--train-joint', action='store_true')
    ap.add_argument('--lr-joint', type=float, default=2e-4)
    ap.add_argument('--dev-at-start', action='store_true')
    ap.add_argument('--dev-synth', default='', help="held-out synthetic manifest 'path' (never in --train)")
    ap.add_argument('--dev-synth-n', type=int, default=300)
    ap.add_argument('--save-evals', action='store_true', help='keep a checkpoint + dev hypotheses at every evaluation')
    ap.add_argument('--keep-evals', type=int, default=0,
                    help='with --save-evals, keep only the N most recent stepN checkpoints (2.4 GB each; 0 = all)')
    ap.add_argument('--loader-timeout', type=float, default=600.0,
                    help='seconds without a batch before the data workers are killed and restarted (max 5 times)')
    ap.add_argument('--p-speed', type=float, default=0.5)
    ap.add_argument('--speed-min', type=float, default=0.95)
    ap.add_argument('--speed-max', type=float, default=1.15)
    ap.add_argument('--fastemit', type=float, default=0.0, help='FastEmit lambda (label-emission gradient boost)')
    ap.add_argument('--adv-engine', type=float, default=0.0, metavar='LAMBDA',
                    help='reverse the TTS spec classifier gradient into the encoder (0 = off)')
    ap.add_argument('--adv-human', type=float, default=0.0, metavar='LAMBDA',
                    help='reverse a human-vs-TTS classifier trained on --human/--twins pairs into the encoder (0 = off)')
    ap.add_argument('--human', default='', help='comma list of manifest globs of real clips (asr/human_twins.py pool)')
    ap.add_argument('--twins', default='', help='comma list of manifest globs of their TTS twins (human_twins.py twins)')
    ap.add_argument('--p-human', type=float, default=0.1,
                    help='with --adv-human, prob. that the next stream item is a human/twin pair instead of an ATC utterance')
    ap.add_argument('--adv-hidden', type=int, default=256, help='engine classifier hidden width')
    ap.add_argument('--adv-lr', type=float, default=1e-3, help='engine classifier AdamW base learning rate')
    ap.add_argument('--adv-warm', type=float, default=0.3, help='fraction of steps to ramp reversal (0 = immediate)')
    ap.add_argument('--spec-fw', type=int, default=20, help='SpecAugment max frequency-mask width (mel bins)')
    ap.add_argument('--ema', type=float, default=0.0, help='EMA decay of the weights (0 = off); dev/best use the EMA')
    ap.add_argument('--anchor', type=float, default=0.0,
                    help='per-step pull of trainable weights toward --anchor-from (decoupled L2-SP; 0 = off)')
    ap.add_argument('--anchor-from', default='nvidia/nemotron-3.5-asr-streaming-0.6b')
    ap.add_argument('--dec-freeze-frac', type=float, default=0.0,
                    help='freeze the RNN-T predictor for the last fraction of the steps (run6 autopsy: ILM drift)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    try:
        sw = [float(x) for x in a.style_w.split(',')]
    except ValueError:
        sw = []
    if len(sw) != 3 or not all(math.isfinite(x) and x >= 0 for x in sw) or sum(sw) <= 0:
        ap.error('--style-w needs three nonnegative weights for atco2,uwb,wild, e.g. 0.4,0.4,0.2')
    if a.dev_uwb_train and not [x for x in a.dev_seeds.split(',') if x.strip()]:
        ap.error('--dev-seeds is empty')
    if not 0 < a.llrd <= 1:
        ap.error('--llrd must be in (0, 1]')
    if a.adv_engine and a.p_art > 0:
        ap.error('--p-art mixes a background talker from another clip, which breaks --adv-engine labels')
    if a.llrd != 1.0 and a.opt != 'muon':
        ap.error('--llrd is implemented for --opt muon only')
    if not math.isfinite(a.adv_engine) or a.adv_engine < 0:
        ap.error('--adv-engine must be finite and nonnegative')
    if not math.isfinite(a.adv_human) or a.adv_human < 0:
        ap.error('--adv-human must be finite and nonnegative')
    if a.adv_human and a.adv_engine:
        ap.error('--adv-human and --adv-engine share the adversary head: use one')
    if a.adv_human and not (a.human and a.twins):
        ap.error('--adv-human needs --human and --twins manifests')
    if a.adv_human and not 0 < a.p_human < 1:
        ap.error('--p-human must be in (0, 1)')
    if (a.adv_engine or a.adv_human) and not 0 <= a.adv_warm <= 1:
        ap.error('--adv-warm must be between 0 and 1')

    from transformers import AutoModelForRNNT, AutoProcessor
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = 'cuda'
    processor = AutoProcessor.from_pretrained(a.model)
    sp = sp_tokenizer(a.model)
    sp_path = _sp_file(a.model)
    model = AutoModelForRNNT.from_pretrained(a.model, dtype=torch.float32).to(device)
    # HF config ships layerdrop=0.1: whole encoder layers skipped at random wrecks a cache-aware model
    # (~10 % of batches explode to >2000 nats/token). Disable it everywhere.
    for m in model.modules():
        if isinstance(getattr(m, 'layerdrop', None), float):
            m.layerdrop = 0.0
    model.train()
    blank_id = model.config.blank_token_id
    emb = model.decoder.embedding.weight
    with torch.no_grad():
        emb[blank_id].zero_()
    emb.register_hook(lambda g: g.index_fill(0, torch.tensor([blank_id], device=g.device), 0.0))
    if a.freeze_pre:
        for n, p in model.named_parameters():
            if 'subsampling' in n or 'pre_encode' in n:
                p.requires_grad_(False)
    if a.freeze_layers > 0:
        # Per-layer interpolation showed the synthetic-to-real gap lives in the low encoder layers (base-like low
        # layers + fine-tuned top layers won): keep encoder.layers.0..N-1 fixed and adapt only the upper stack.
        for n, p in model.named_parameters():
            m = re.match(r'encoder\.layers\.(\d+)\.', n)
            if m and int(m.group(1)) < a.freeze_layers:
                p.requires_grad_(False)
        # Frozen layers stay in eval mode (conv BatchNorm running stats and dropout), also after dev_eval's train().
        frozen_mods = list(model.encoder.layers[:a.freeze_layers])
        _train = model.train

        def train_keep_frozen(mode=True):
            _train(mode)
            for fm in frozen_mods:
                fm.eval()
            return model
        model.train = train_keep_frozen
        model.train()
        print(f'frozen encoder layers 0..{a.freeze_layers - 1}', flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f'trainable params: {sum(p.numel() for p in params) / 1e6:.1f}M', flush=True)
    lr_fn = lambda s: min(1.0, (s + 1) / a.warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, max(0, s - a.warmup) / max(1, a.steps - a.warmup)))))
    if a.opt == 'muon':
        # Scale-aware groups (run3 autopsy): Nemotron's joint.head is ~160x larger than ordinary layers and the
        # tensors feeding it (L23 norm_out, encoder/prompt projectors) are tiny, so one flat lr over-moves the
        # bottleneck + LSTM predictor (synthetic-grammar ILM overfit: by->bye) while the acoustic encoder barely moves.
        #   muon : encoder hidden 2-D matrices, lr * muon_lr_mult
        #   enc  : other encoder weights (1x1/depthwise convs [C,C,1] that Muon cannot take, pos terms), lr
        #   norm : every 1-D norm/bias tensor, lr * lr_norm_mult, no weight decay
        #   proj : subsampling front-end + encoder/prompt projectors, lr * lr_proj_mult
        #   dec  : RNN-T predictor (LSTM, embedding, decoder projector), lr_dec
        #   joint: frozen unless --train-joint
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]

        def group(n, p):
            if n.startswith('joint.'):
                return 'joint'
            if n.startswith('decoder.'):
                return 'dec'
            if 'subsampling' in n or 'projector' in n:
                return 'norm' if p.ndim == 1 else 'proj'
            if p.ndim == 1:
                return 'norm'
            if (p.ndim == 2 and n.startswith('encoder.') and 'pos' not in n and min(p.shape) >= 64):
                return 'muon'
            return 'enc'
        G, GN = {}, {}
        for n, p in named:
            G.setdefault(group(n, p), []).append(p)
            GN.setdefault(group(n, p), []).append(n)
        if not a.train_joint:
            GN.pop('joint', None)
            for p in G.pop('joint', []):
                p.requires_grad_(False)
        n_layers = len(model.encoder.layers)

        def by_layer(key, lr, wd):
            """Param groups of `key`, split by layer-wise lr decay (--llrd): encoder layer i gets
            lr * llrd^(n_layers-1-i), so low layers (where synthetic fine-tuning hurts real speech) move less."""
            if a.llrd == 1.0:
                return [dict(params=G.get(key, []), lr=lr, weight_decay=wd)]
            out = {}
            for n, p in zip(GN.get(key, []), G.get(key, [])):
                m = re.match(r'encoder\.layers\.(\d+)\.', n)
                mult = a.llrd ** (n_layers - 1 - int(m.group(1))) if m else 1.0
                out.setdefault(mult, []).append(p)
            return [dict(params=v, lr=lr * k, weight_decay=wd) for k, v in sorted(out.items())]
        for k, v in G.items():
            print(f'group {k}: {sum(p.numel() for p in v) / 1e6:.2f}M', flush=True)
        params = [p for v in G.values() for p in v]
        ag = [*by_layer('enc', a.lr, a.wd),
              *by_layer('norm', a.lr * a.lr_norm_mult, 0.0),
              dict(params=G.get('proj', []), lr=a.lr * a.lr_proj_mult, weight_decay=a.wd),
              dict(params=G.get('dec', []), lr=a.lr_dec, weight_decay=0.0)]
        if a.train_joint:
            ag.append(dict(params=G.get('joint', []), lr=a.lr_joint, weight_decay=0.0))
        if a.llrd != 1.0:
            print(f'layer-wise lr decay {a.llrd}: layer 0 x{a.llrd ** (n_layers - 1):.3f}, layer {n_layers - 1} x1', flush=True)
        opts = [torch.optim.Muon(by_layer('muon', a.lr * a.muon_lr_mult, a.wd), lr=a.lr * a.muon_lr_mult, weight_decay=a.wd, momentum=0.95, nesterov=True,
                                 adjust_lr_fn='match_rms_adamw'),
                torch.optim.AdamW([g for g in ag if g['params']], lr=a.lr, betas=(0.9, 0.98), fused=True)]
    else:
        opts = [torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98), fused=True)]
    # Both optimizer layouts end in AdamW. Keep the head outside model and the EMA parameter list.
    specs = a.train.split(',')
    adv_head = adv_stats = None
    clip_params = params
    pairs = load_twin_pairs(a.human, a.twins) if a.adv_human else []
    if a.adv_human:
        print(f'human/TTS twin pairs: {len(pairs)}, p_human {a.p_human}, lambda {a.adv_human}', flush=True)
        if len(pairs) < 100:
            raise SystemExit(f'only {len(pairs)} human/twin pairs: check --human/--twins')
    if a.adv_engine or a.adv_human:
        adv_head = EngineHead(model.joint.head.in_features, a.adv_hidden, 2 if a.adv_human else len(specs)).to(device)
        head_params = list(adv_head.parameters())
        opts[-1].add_param_group(dict(params=head_params, lr=a.adv_lr, weight_decay=a.wd))
        clip_params = params + head_params
        adv_totals = torch.zeros(3, device=device)
        adv_stats = torch.empty_like(adv_totals)
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, lr_fn) for o in opts]

    sources = [read_manifest(s) for s in specs]
    for (rows, w, _), s in zip(sources, specs):
        print(f'source {s}: {len(rows)} rows, {sum(r["duration"] for r in rows) / 3600:.1f} h, weight {w}', flush=True)
    ds = MixDataset(sources, p_fly=a.p_fly, p_concat=a.p_concat, p_clip=a.p_clip, max_dur=a.max_dur, seed=a.seed,
                    p_speed=a.p_speed, speed=(a.speed_min, a.speed_max), label_engines=bool(a.adv_engine),
                    p_voice=a.p_voice, voice_corr=a.voice_corr, p_vq=a.p_vq, p_art=a.p_art,
                    style_w=tuple(float(x) for x in a.style_w.split(',')), pairs=pairs, p_human=a.p_human)
    def make_loader():
        # timeout: a worker stuck in C code (as Praat once was) would otherwise stall the run silently at 0 % GPU
        if a.workers == 0:
            return torch.utils.data.DataLoader(ds, batch_size=None, num_workers=0)
        return torch.utils.data.DataLoader(ds, batch_size=None, num_workers=a.workers, prefetch_factor=8,
                                           persistent_workers=True, timeout=a.loader_timeout)
    dl = make_loader()
    restarts = 0
    dev = load_dev_multi(a.dev_uwb_train, a.dev_seeds, a.dev_atcosim, a.dev_tartan) or None
    dev_syn = load_dev_synth(a.dev_synth, a.dev_synth_n) if a.dev_synth else None
    log = open(os.path.join(a.out, 'train_log.jsonl'), 'a', encoding='utf-8')
    bad_log = open(os.path.join(a.out, 'dropped_samples.jsonl'), 'a', encoding='utf-8')
    dropped = 0
    if dev and a.dev_at_start:
        d0 = dev_eval(model, processor, dev)
        print(f'[dev step 0] {d0}', flush=True)
        log.write(json.dumps({'step': 0, 'dev': d0}) + '\n')
    best = float('inf')
    # EMA of the weights: Muon's late updates in L00-L17 are ~orthogonal run to run (diffusion, run6 autopsy);
    # averaging keeps the consistent part. Warm-up: decay grows as (1+s)/(10+s) up to --ema.
    ema = [p.detach().clone() for p in params] if a.ema > 0 else None
    # Anchor (decoupled L2-SP): after each step pull trainable weights toward a reference checkpoint (default
    # the pretrained base). Post-hoc 85/15 interpolation with the base cut run19 dev WER 20.77 -> 20.12: synthetic
    # fine-tuning erodes real-speech robustness that the base still holds.
    anc_p = anc_ref = None
    if a.anchor > 0:
        from safetensors.torch import load_file
        ref_dir = a.anchor_from if os.path.isdir(a.anchor_from) else __import__('huggingface_hub').snapshot_download(a.anchor_from)
        ref = {}
        for f in sorted(os.listdir(ref_dir)):
            if f.endswith('.safetensors'):
                ref.update(load_file(os.path.join(ref_dir, f)))
        ids = {id(p) for p in params}
        anc_p, anc_ref = [], []
        for n, p in model.named_parameters():
            if id(p) in ids and n in ref and ref[n].shape == p.shape:
                anc_p.append(p)
                anc_ref.append(ref[n].to(p.device, p.dtype))
        del ref
        print(f'anchor {a.anchor} toward {ref_dir}: {sum(p.numel() for p in anc_p) / 1e6:.1f}M params', flush=True)

    def swap_ema():
        if ema is not None:
            with torch.no_grad():
                for p, e in zip(params, ema):
                    tmp = p.detach().clone()
                    p.copy_(e)
                    e.copy_(tmp)
    dec_frozen = False
    t0, sec_seen, run_loss = time.time(), 0.0, []
    it = batches(iter(dl), a.batch_sec)
    for step in range(1, a.steps + 1):
        if a.dec_freeze_frac > 0 and not dec_frozen and step > a.steps * (1 - a.dec_freeze_frac):
            for n, p in model.named_parameters():
                if n.startswith('decoder.'):
                    p.requires_grad_(False)
                    p.grad = None
            dec_frozen = True
            print(f'decoder frozen from step {step}', flush=True)
        while True:
            try:
                batch = next(it)
                break
            except RuntimeError as e:
                if 'timed out' not in str(e) or restarts >= 5:
                    raise
                restarts += 1
                print(f'data loader stalled > {a.loader_timeout:.0f} s at step {step}: restarting workers ({restarts}/5)',
                      flush=True)
                stop_loader(dl)
                dl = make_loader()
                it = batches(iter(dl), a.batch_sec)
        la = int(rng.choice(LOOKAHEADS, p=LA_WEIGHTS))
        scale = adv_lambda(step, a.steps, a.adv_engine or a.adv_human, a.adv_warm) if adv_head is not None else 0.0
        try:
            loss, n_bad = rnnt_step(
                model, processor, sp, batch, la, device, rng, a.joint_chunk, bad_log=bad_log,
                p_vtlp=a.p_vtlp, p_eq=a.p_eq, p_tempo=a.p_tempo, tempo=(1.0, a.tempo_max), tempo_vary=a.tempo_vary,
                spec_fw=a.spec_fw, fastemit=a.fastemit, adv_head=adv_head, adv_scale=scale, adv_stats=adv_stats)
            dropped += n_bad
        except torch.OutOfMemoryError:
            for o in opts:
                o.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print(f'OOM at step {step} (B={len(batch)}, maxdur={max(len(b["audio"]) for b in batch) / SR:.1f}s) - skipped', flush=True)
            continue
        gn = torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
        if not math.isfinite(loss) or not torch.isfinite(gn):
            for o in opts:
                o.zero_grad(set_to_none=True)
            continue
        for o, sc in zip(opts, scheds):
            o.step()
            sc.step()
            o.zero_grad(set_to_none=True)
        if anc_p:
            with torch.no_grad():
                torch._foreach_lerp_(anc_p, anc_ref, a.anchor)
        if ema is not None:
            dcy = min(a.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                torch._foreach_lerp_(ema, [p.detach() for p in params], 1 - dcy)
        run_loss.append(loss)
        if adv_stats is not None:
            adv_totals += adv_stats
        sec_seen += sum(len(b['audio']) for b in batch) / SR
        if step % a.log_every == 0:
            el = time.time() - t0
            msg = {'step': step, 'loss': round(float(np.mean(run_loss)), 4), 'gn': round(float(gn), 2),
                   'lr': scheds[-1].get_last_lr()[0], 'audio_h': round(sec_seen / 3600, 2), 'h_per_h': round(sec_seen / el, 1),
                   'mem_gb': round(torch.cuda.max_memory_allocated() / 1e9, 1), 'dropped': dropped}
            if adv_head is not None:
                total, correct, count = adv_totals.tolist()
                msg.update(adv_loss=round(total / count, 4) if count else 0.0,
                           adv_acc=round(correct / count, 4) if count else None, lambda_p=round(scale, 6))
                adv_totals.zero_()
            print(json.dumps(msg), flush=True)
            log.write(json.dumps(msg) + '\n')
            log.flush()
            run_loss = []
        if dev and (step % a.eval_every == 0 or step == a.steps):
            swap_ema()
            d = dev_eval(model, processor, dev, dump=os.path.join(a.out, f'dev_hyps_{step}.jsonl') if a.save_evals else None)
            print(f'[dev step {step}] {d}', flush=True)
            rec = {'step': step, 'dev': d}
            if dev_syn:
                d_syn = dev_eval(model, processor, dev_syn, lookaheads=(6,))
                rec['dev_synth'] = d_syn
                print(f'[dev-synth step {step}] {d_syn}', flush=True)
            log.write(json.dumps(rec) + '\n')
            if a.save_evals:
                model.save_pretrained(os.path.join(a.out, f'step{step}'))
                prune_evals(a.out, a.keep_evals)
            score = float(np.mean(list(d.values())))
            if score < best:
                best = score
                model.save_pretrained(os.path.join(a.out, 'best'))
                processor.save_pretrained(os.path.join(a.out, 'best'))
                shutil.copy(sp_path, os.path.join(a.out, 'best', 'tokenizer.model'))
                print(f'  -> new best {best:.2f}, saved', flush=True)
            swap_ema()
            model.train()
    model.save_pretrained(os.path.join(a.out, 'last'))
    processor.save_pretrained(os.path.join(a.out, 'last'))
    shutil.copy(sp_path, os.path.join(a.out, 'last', 'tokenizer.model'))
    print('done', flush=True)


if __name__ == '__main__':
    main()
