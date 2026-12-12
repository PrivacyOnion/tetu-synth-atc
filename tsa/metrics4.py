"""Signal-level measurements used to compare synthetic radio speech with real ATCO2 / UWB-ATCC clips.

- noise-follows-voice: level of the out-of-speech-band noise during syllables vs in the pauses of the same
  transmission (dB), and how much that noise level moves (stationarity)
- comb / echo: strongest peak of the real cepstrum of noise-dominated frames between 0.7 and 12 ms
- band levels, spectral tilt, SNR, onset/offset behaviour
"""
import numpy as np

FS = 16000
NF, HOP = 400, 160
WIN = np.hanning(NF)
FREQS = np.fft.rfftfreq(512, 1 / FS)


def stft_pow(x):
    if len(x) < NF:
        x = np.pad(x, (0, NF - len(x)))
    n = 1 + (len(x) - NF) // HOP
    idx = np.arange(NF)[None, :] + HOP * np.arange(n)[:, None]
    return np.abs(np.fft.rfft(x[idx] * WIN, 512)) ** 2 + 1e-14


def band_db(P, lo, hi):
    m = (FREQS >= lo) & (FREQS < hi)
    return 10 * np.log10(P[:, m].mean(1) + 1e-14)


def is_wideband(P):
    """content above 4 kHz that is not just the anti-alias skirt"""
    hi = band_db(P, 4600, 7400)
    mid = band_db(P, 3300, 3800)
    return np.median(hi) > np.median(mid) - 25


def measure(x):
    x = np.asarray(x, dtype=np.float64)
    P = stft_pow(x)
    sp = band_db(P, 300, 2600)
    wide = is_wideband(P)
    hf = band_db(P, 4600, 7400) if wide else band_db(P, 3250, 3800)
    lo, hi = np.percentile(sp, 10), np.percentile(sp, 95)
    thr = lo + 0.55 * (hi - lo)
    act = sp > thr
    out = dict(wide=bool(wide), sp_range=float(hi - lo))
    idx = np.where(act)[0]
    if len(idx) < 5:
        return out
    a, b = idx[0], idx[-1]
    inside = np.zeros(len(sp), bool); inside[a:b + 1] = True
    # pauses inside the transmission, away from syllable edges
    quiet = sp < lo + 0.25 * (hi - lo)
    edge = np.convolve(act.astype(float), np.ones(7), mode='same') > 0
    pause = inside & quiet & ~edge
    loud = act & (sp > lo + 0.75 * (hi - lo))
    out['n_pause'] = int(pause.sum())
    if pause.sum() >= 4 and loud.sum() >= 4:
        out['nfv_db'] = float(np.median(hf[loud]) - np.median(hf[pause]))      # >0: noise rises with the voice; <0: ducks
        out['pause_sp_db'] = float(np.median(sp[pause]) - np.median(sp[loud]))  # speech-band floor in pauses vs syllables
    if pause.sum() >= 6:
        out['hf_pause_std'] = float(np.std(hf[pause]))
    # outside the speech (lead/trail) vs pauses: squelch / carrier quieting
    outside = ~inside
    if outside.sum() >= 4 and pause.sum() >= 4:
        out['out_vs_pause_db'] = float(np.median(hf[outside]) - np.median(hf[pause]))
    # comb / echo: cepstral peak on the frames with the least speech
    nf = np.argsort(sp)[:max(8, len(sp) // 5)]
    lp = np.log(P[nf][:, (FREQS >= 200) & (FREQS <= (7600 if wide else 3700))])
    lp = lp - lp.mean(1, keepdims=True)
    cep = np.abs(np.fft.irfft(lp, axis=1)).mean(0)
    df = (FREQS[1] - FREQS[0])
    q = np.arange(len(cep)) / (2 * (len(cep) - 1) * df) if len(cep) > 1 else np.zeros(1)
    m = (q >= 0.0007) & (q <= 0.012)
    if m.any():
        base = np.median(cep[m])
        out['comb'] = float(cep[m].max() / (base + 1e-9))
    out['tilt'] = float(np.median(band_db(P[act], 2000, 3000)) - np.median(band_db(P[act], 400, 1000)))
    out['lf'] = float(np.median(band_db(P[act], 60, 250)) - np.median(band_db(P[act], 400, 1000)))
    out['snr_hf'] = float(np.median(sp[loud]) - np.median(hf[pause])) if pause.sum() >= 4 and loud.sum() >= 4 else np.nan
    return out


def summarize(rows, keys=('nfv_db', 'pause_sp_db', 'hf_pause_std', 'out_vs_pause_db', 'comb', 'tilt', 'lf', 'snr_hf', 'sp_range')):
    import pandas as pd
    d = pd.DataFrame(rows)
    res = {}
    for k in keys:
        if k in d:
            v = d[k].dropna()
            if len(v):
                res[k] = [round(float(np.percentile(v, p)), 2) for p in (10, 50, 90)] + [int(len(v))]
    res['wide_frac'] = round(float(d['wide'].mean()), 2) if 'wide' in d else None
    return res

def pause_rise(x):
    """In-band noise floor at the end of long pauses minus at their start (dB): >0 when a compressor
    recovers gain during the pause (background noise swells between words)."""
    P = stft_pow(np.asarray(x, dtype=np.float64))
    sp = band_db(P, 300, 2600)
    lo, hi = np.percentile(sp, 10), np.percentile(sp, 95)
    act = sp > lo + 0.55 * (hi - lo)
    idx = np.where(act)[0]
    if len(idx) < 5:
        return None
    vals = []
    i = idx[0]
    while i < idx[-1]:
        if act[i]:
            i += 1; continue
        j = i
        while j < len(act) and not act[j]:
            j += 1
        L = j - i
        if L >= 28 and j <= idx[-1]:   # pause >= 280 ms inside the transmission
            early = sp[i + 4:i + 12]; late = sp[j - 10:j - 2]
            vals.append(float(np.median(late) - np.median(early)))
        i = j
    return float(np.median(vals)) if vals else None


# ----------------------------------------------------------------------------- transcript normalisation for WER
_FR_NUM = {'0': 'zéro', '1': 'un', '2': 'deux', '3': 'trois', '4': 'quatre', '5': 'cinq', '6': 'six', '7': 'sept', '8': 'huit', '9': 'neuf'}


def _fr_phon(w):
    """French homophones collapse to one written form: montez = monté = montés = monter, charlies = charlie"""
    if len(w) > 3 and w[-1] in 'sxt' and w not in ('sept', 'huit', 'ouest', 'est', 'vent', 'cent', 'avant', 'droit', 'fois'):
        w = w[:-1]
    for a, b in (('ez', 'e'), ('er', 'e'), ('ee', 'e'), ('ai', 'e')):
        if len(w) > 3 and w.endswith(a):
            w = w[:-len(a)] + b
            break
    return w


def norm_words(s, lang):
    import re, unicodedata
    s = s.lower().replace("'", ' ').replace('’', ' ').replace('-', ' ').replace('œ', 'oe').replace('æ', 'ae')
    if lang == 'fr':
        s = re.sub(r'\d', lambda m: ' ' + _FR_NUM[m.group(0)] + ' ', s)
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode()
    words = re.sub(r'[^a-z ]', ' ', s).split()
    return [_fr_phon(w) for w in words] if lang == 'fr' else words


def wer_counts(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(hyp) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(hyp)], max(len(ref), 1)
