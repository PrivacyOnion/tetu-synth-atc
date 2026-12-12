"""v5.1 clean-voice post-processing for the Chatterbox French voices (16 kHz in, 16 kHz out).

trim(y)          cut what is before the first word sound and after the last one, keeping 40-60 ms before and
                 60-100 ms after (v5.0 kept 10 ms before, which could shave the voicing off a first 'd' or 'b');
                 breaths and exhalations at either end are cut too.
truncated(y)     the TTS stopped in the middle of a sound (last syllable clipped): counts as a failed attempt.
gaps(y)          find the gaps between words: silence OR breath. A breath here = unvoiced, 20 dB or more below
                 the speech level, spectral centroid under 3.2 kHz (so an 's' or 'ch' is never taken), 120 ms or
                 longer. Chatterbox copies the inhalations of the parliament speakers it imitates; v5.0 only looked
                 for true silence, so those gasps stayed in the middle of messages and the radio ALC pumped them up.
regap(y, rng)    replace every gap by a short pause like real radio speech: 75 % 50-110 ms, 25 % 120-200 ms,
                 at a quiet floor (no digital silence), joined with 8 ms crossfades.
tempo(y, f)      ffmpeg atempo (kept: Rubber Band scored worse on DNSMOS SIG, 3.09 vs 3.41 at x1.3).
"""
import subprocess
import numpy as np, pyworld as pw

FS = 16000
HOP = 160


def _frames(y, win=400):
    if len(y) < win:
        y = np.pad(y, (0, win - len(y)))
    n = 1 + (len(y) - win) // HOP
    idx = np.arange(win)[None, :] + HOP * np.arange(n)[:, None]
    X = np.abs(np.fft.rfft(y[idx] * np.hanning(win), axis=1)) ** 2
    f = np.fft.rfftfreq(win, 1 / FS)
    band = 10 * np.log10(X[:, (f >= 250) & (f <= 3800)].mean(1) + 1e-12)
    full = 10 * np.log10(X.mean(1) + 1e-12)
    cen = (X * f[None, :]).sum(1) / (X.sum(1) + 1e-12)
    return band, full, cen


def _speechlike(full, f0, cen):
    """frames that belong to the words: voiced, or loud, or a sibilant (s, ch); not breath or mouth noise"""
    L = full - np.percentile(full, 95)
    return ((f0 > 0) & (L > -40)) | (L > -22) | ((cen > 3500) & (L > -30))


def trim(y, rng=None):
    """keep 40-60 ms before the first word sound and 60-100 ms after the last one; breaths or exhalations before
    or after the message are cut (Chatterbox copies the speaker's breathing; the radio ALC would lift it)"""
    rng = rng or np.random.default_rng(0)
    if len(y) < 400:
        return np.asarray(y, dtype=np.float32)
    band, full, cen = _frames(y)
    f0, _ = pw.dio(np.ascontiguousarray(y, dtype=np.float64), FS, f0_floor=60, f0_ceil=420, frame_period=10)
    f0 = np.pad(f0, (0, max(0, len(full) - len(f0))))[:len(full)]
    ok = np.where(_speechlike(full, f0, cen))[0]
    if len(ok) == 0:
        return y
    a = max(0, ok[0] * HOP - int(rng.uniform(0.04, 0.06) * FS))
    b = min(len(y), (ok[-1] + 2) * HOP + int(rng.uniform(0.06, 0.10) * FS))
    z = y[a:b].copy()
    fi, fo = min(int(0.005 * FS), len(z)), min(int(0.03 * FS), len(z))
    if fi > 1:
        z[:fi] *= np.linspace(0, 1, fi)
    if fo > 1:
        z[-fo:] *= np.linspace(1, 0, fo) ** 2
    return z


def truncated(y):
    """the TTS output stops while a sound is still loud (last word clipped)"""
    _, full, _ = _frames(y)
    return bool(len(full) > 10 and full[-3:].max() > np.percentile(full, 95) - 20)


def gaps(y, min_ms=120):
    if len(y) < 400:
        return []
    band, full, cen = _frames(y)
    f0, _ = pw.dio(np.ascontiguousarray(y, dtype=np.float64), FS, f0_floor=60, f0_ceil=420, frame_period=10)
    f0 = np.pad(f0, (0, max(0, len(band) - len(f0))))[:len(band)]
    sp = np.percentile(band, 90)
    quiet = band < sp - 38                                                  # silence
    breath = (band < sp - 20) & (f0 <= 0) & (cen < 3200)                     # inhalation / mouth noise
    g = quiet | breath
    out, i = [], 0
    while i < len(g):
        if g[i]:
            j = i
            while j < len(g) and g[j]:
                j += 1
            if (j - i) * 10 >= min_ms and i > 3 and j < len(g) - 3:
                out.append((i * HOP, j * HOP, bool(breath[i:j].mean() > 0.3 and (band[i:j] > sp - 38).mean() > 0.3)))
            i = j
        else:
            i += 1
    return out


def regap(y, rng, min_ms=120):
    gs = gaps(y, min_ms)
    if not gs:
        return y, 0, 0
    floor = 10 ** (-70 / 20)
    pieces, last = [], 0
    for a, b, _ in gs:
        pieces.append(y[last:a])
        L = int((rng.uniform(0.05, 0.11) if rng.random() < 0.75 else rng.uniform(0.12, 0.2)) * FS)
        pieces.append((rng.standard_normal(L) * floor).astype(np.float32))
        last = b
    pieces.append(y[last:])
    z = pieces[0]
    for p in pieces[1:]:
        L = min(128, len(z), len(p))
        if L < 2:
            z = np.concatenate([z, p]); continue
        w = np.linspace(0, 1, L, dtype=np.float32)
        z = np.concatenate([z[:-L], z[-L:] * (1 - w) + p[:L] * w, p[L:]])
    return z.astype(np.float32), len(gs), sum(1 for g in gs if g[2])


def _atempo_chain(factor):
    """Build valid ffmpeg atempo filter chain (each stage constrained to [0.5, 2.0])."""
    f = float(factor)
    if not np.isfinite(f) or f <= 0:
        raise ValueError(f'atempo factor must be finite and > 0, got {factor}')
    parts = []
    while f > 2.0:
        parts.append('atempo=2.000')
        f /= 2.0
    while f < 0.5:
        parts.append('atempo=0.500')
        f /= 0.5
    parts.append(f'atempo={f:.3f}')
    return ','.join(parts)


def tempo(y, factor):
    if abs(factor - 1) < 0.02:
        return np.asarray(y, np.float32)
    pcm = (np.clip(y, -1, 1) * 32767).astype('<i2').tobytes()
    p = subprocess.run(['ffmpeg', '-loglevel', 'error', '-f', 's16le', '-ar', '16000', '-ac', '1', '-i', 'pipe:0',
                        '-filter:a', _atempo_chain(factor), '-f', 's16le', '-ar', '16000', '-ac', '1', 'pipe:1'],
                       input=pcm, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode(errors='replace')[:300])
    return np.frombuffer(p.stdout, dtype='<i2').astype(np.float32) / 32767
