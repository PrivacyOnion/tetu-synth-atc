"""Prosody / rhythm / room audit for real and synthetic ATC clips.

Per clip: syllable rate (espeak syllable nuclei / speech span), articulation rate (pauses removed), pauses,
F0 level and movement (WORLD dio+stonemask), pitch glitches (octave jumps), decay time after word offsets
(reverb proxy: time for the level to fall 20 dB), noise floor in pauses, onset level (cut onsets).

usage (as a module): rows = audit(list_of (wav_path_or_array, text, lang, sr)) ; summarize(rows)
"""
import os
import numpy as np, soundfile as sf, soxr, pyworld as pw
import espeakng_loader
os.environ.setdefault('ESPEAK_DATA_PATH', espeakng_loader.get_data_path())
from phonemizer.backend.espeak.wrapper import EspeakWrapper
EspeakWrapper.set_library(espeakng_loader.get_library_path())
from phonemizer.backend import EspeakBackend

VOW = set('aeiouyɑɐɒæɔəɘɚɛɜɞɤɨɪʉʊʌʏøœɶɯɵᵻ')
_BE = {}


def _backend(lang):
    if lang not in _BE:
        _BE[lang] = EspeakBackend({'fr': 'fr-fr', 'en': 'en-us'}[lang], preserve_punctuation=False, with_stress=False,
                                   language_switch='remove-flags')
    return _BE[lang]


def phonemes(texts, lang):
    return _backend(lang).phonemize(list(texts), strip=True, njobs=1)


def n_syll(ipa):
    n, prev = 0, False
    for ch in ipa:
        v = ch in VOW
        if v and not prev:
            n += 1
        if ch in 'ː̃ˑ':      # length / nasal marks keep the nucleus
            continue
        prev = v
    return n


def load(x, sr=None):
    if isinstance(x, str):
        y, sr = sf.read(x, dtype='float32')
    else:
        y = np.asarray(x, np.float32)
        if sr is None:
            sr = 16000
    if y.ndim > 1:
        y = y.mean(1)
    if sr != 16000:
        y = soxr.resample(y, sr, 16000).astype(np.float32)
    return y


def frames_db(y, win=400, hop=160, band=(250, 3800)):
    if len(y) < win:
        y = np.pad(y, (0, win - len(y)))
    n = 1 + (len(y) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    X = np.fft.rfft(y[idx] * np.hanning(win), axis=1)
    f = np.fft.rfftfreq(win, 1 / 16000)
    m = (f >= band[0]) & (f <= band[1])
    return 10 * np.log10(np.mean(np.abs(X[:, m]) ** 2, 1) + 1e-12)


def speech_mask(e, clean):
    p10, p95 = np.percentile(e, 10), np.percentile(e, 95)
    thr = max(p10 + 0.35 * (p95 - p10), p95 - (38 if clean else 30))
    s = e > thr
    # drop islands shorter than 30 ms
    out = s.copy()
    i = 0
    while i < len(s):
        if s[i]:
            j = i
            while j < len(s) and s[j]:
                j += 1
            if j - i < 3:
                out[i:j] = False
            i = j
        else:
            i += 1
    return out, p95 - p10


def runs(mask, val):
    r, i = [], 0
    while i < len(mask):
        if mask[i] == val:
            j = i
            while j < len(mask) and mask[j] == val:
                j += 1
            r.append((i, j))
            i = j
        else:
            i += 1
    return r


def decay_t20(y):
    """median time (ms) for the level to fall 20 dB after a word offset (5 ms hop, full band)"""
    e = frames_db(y, win=160, hop=80, band=(100, 7000))
    pk = np.percentile(e, 98)
    out = []
    t = 1
    while t < len(e) - 2:
        if e[t] >= pk - 18 and e[t + 1] < e[t] - 1.5:
            # walk down
            s0 = e[t]
            j = t + 1
            t5 = t25 = None
            while j < min(len(e), t + 100):              # up to 500 ms
                if e[j] > s0 - 2:                           # level came back: not a clean offset
                    break
                if t5 is None and e[j] <= s0 - 5:
                    t5 = j
                if e[j] <= s0 - 25:
                    t25 = j
                    break
                j += 1
            if t5 is not None and t25 is not None:
                out.append((t25 - t5) * 5.0)
                t = j
                continue
        t += 1
    return (float(np.median(out)), len(out)) if out else (np.nan, 0)


def f0_stats(y):
    x = y.astype(np.float64)
    f0, t = pw.dio(x, 16000, f0_floor=60, f0_ceil=420, frame_period=10)
    f0 = pw.stonemask(x, f0, t, 16000)
    v = f0[f0 > 0]
    if len(v) < 20:
        return dict(f0_med=np.nan, f0_sd=np.nan, f0_rng=np.nan, f0_jump=np.nan, f0_slope=np.nan, f0_final=np.nan)
    med = np.median(v)
    st = 12 * np.log2(v / med)
    vi = np.where(f0 > 0)[0]
    d = np.diff(12 * np.log2(f0[vi] / med))
    adj = np.diff(vi) == 1
    jumps = np.mean(np.abs(d[adj]) > 5) if adj.any() else 0
    # declination over the voiced frames (st per second)
    slope = np.polyfit(vi * 0.01, st, 1)[0]
    tail = st[-25:]
    return dict(f0_med=float(med), f0_sd=float(np.std(st)), f0_rng=float(np.percentile(st, 95) - np.percentile(st, 5)),
                f0_jump=float(jumps), f0_slope=float(slope), f0_final=float(np.median(tail)))


def audit_one(y, text, lang, clean, ipa=None):
    e = frames_db(y)
    s, dyn = speech_mask(e, clean)
    sp = np.where(s)[0]
    if len(sp) < 10:
        return None
    a, b = sp[0], sp[-1] + 1
    span = (b - a) * 0.01
    gaps = [(i, j) for i, j in runs(s[a:b], False)]
    gl = np.array([(j - i) * 0.01 for i, j in gaps]) if gaps else np.zeros(0)
    ph = gl[gl >= 0.15]
    ipa = ipa if ipa is not None else phonemes([text], lang)[0]
    ns = n_syll(ipa)
    row = dict(dur=len(y) / 16000, span=span, syll=ns, syl_rate=ns / span, art_rate=ns / max(0.3, span - ph.sum()),
               n_pause=len(ph), pause_per_s=len(ph) / span, pause_med=float(np.median(ph)) if len(ph) else 0.0,
               pause_frac=float(ph.sum() / span), gap80_med=float(np.median(gl[gl >= 0.08])) if (gl >= 0.08).any() else 0.0,
               dyn=float(dyn), onset_db=float(e[a] - np.percentile(e[s], 90)),
               floor_db=float(np.percentile(e[~s], 50) - np.percentile(e[s], 90)) if (~s).sum() > 5 else np.nan)
    if clean:
        row['t20'], row['n_off'] = decay_t20(y)
    row.update(f0_stats(y[int(a * 160):int(b * 160)]))
    return row


def summarize(rows, keys=('syl_rate', 'art_rate', 'pause_per_s', 'pause_med', 'pause_frac', 'gap80_med', 'f0_sd', 'f0_rng',
                          'f0_jump', 'f0_slope', 't20', 'floor_db', 'onset_db', 'span')):
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows if r is not None and k in r and r[k] == r[k]], float)
        if len(v):
            out[k] = (round(float(np.percentile(v, 25)), 3), round(float(np.median(v)), 3), round(float(np.percentile(v, 75)), 3))
    out['n'] = sum(r is not None for r in rows)
    return out
