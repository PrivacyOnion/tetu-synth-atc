"""VHF AM air-band channel, v4: one physically coherent chain, few effects, all calibrated.

talker scene (cockpit / room noise, only while the PTT is pressed)
 -> boom mic (high-pass, presence peak)
 -> transmitter speech processor: ALC/compressor acting on voice + background together (the background swells
    between words and ducks under syllables), soft clipper, 300-3400 Hz audio filter
 -> AM modulation of a carrier with key-up / key-down ramps, slow fading (rotor modulation for helicopters)
 -> additive RF noise (carrier-to-noise ratio)
 -> receiver: IF filter, envelope detector, carrier-driven AGC (noise burst when there is no carrier,
    quieting while there is), coupling capacitor (key-up / key-down thumps come out of it), audio filter,
    squelch with its tail
 -> recorder: ATCO2-like SDR feed at 16 kHz, or UWB-like tower recorder at 8 kHz
No convolution EQ, no codecs, no looped noise snippets, no random effect cocktail.
"""
import shutil
import subprocess
import numpy as np
from scipy.signal import butter, sosfilt, lfilter, resample_poly
import soxr

FS = 16000
_FFMPEG_BIN = shutil.which('ffmpeg')


def _sos(kind, f, order):
    return butter(order, f, btype=kind, fs=FS, output='sos')


def _shelf(x, f0, gain_db, high):
    """RBJ shelving biquad (S=1)"""
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / FS
    cw, sw = np.cos(w0), np.sin(w0)
    al = sw / 2 * np.sqrt(2)
    sA = 2 * np.sqrt(A) * al
    if high:
        b = [A * ((A + 1) + (A - 1) * cw + sA), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sA)]
        a = [(A + 1) - (A - 1) * cw + sA, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sA]
    else:
        b = [A * ((A + 1) - (A - 1) * cw + sA), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sA)]
        a = [(A + 1) + (A - 1) * cw + sA, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sA]
    return lfilter(np.array(b) / a[0], np.array(a) / a[0], x)


def _peak(x, f0, gain_db, q):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / FS
    al = np.sin(w0) / (2 * q)
    b = np.array([1 + al * A, -2 * np.cos(w0), 1 - al * A])
    a = np.array([1 + al / A, -2 * np.cos(w0), 1 - al / A])
    return lfilter(b / a[0], a / a[0], x)


def _colored(n, rng, slope_db_oct, f_ref=500.0):
    if n < 2:
        return np.zeros(max(0, n), dtype=np.float64)
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / FS)
    f[0] = f[1]
    X *= (f / f_ref) ** (slope_db_oct / 6.02)
    y = np.fft.irfft(X, n)
    return y / (np.std(y) + 1e-12)


def _slow(n, rng, fc):
    """smooth random curve, unit std, bandwidth ~fc Hz"""
    m = max(4, int(n / FS * fc * 2) + 4)
    pts = rng.standard_normal(m)
    y = np.interp(np.linspace(0, m - 1, n), np.arange(m), pts)
    return y / (np.std(y) + 1e-9)


def _tones(n, rng, f0, nh, decay, jitter):
    t = np.arange(n) / FS
    drift = 1 + jitter * _slow(n, rng, 0.3)
    ph = 2 * np.pi * np.cumsum(f0 * drift) / FS
    return sum((decay ** k) * np.sin((k + 1) * ph + rng.uniform(0, 6.3)) for k in range(nh))


AIRCRAFT = {  # cockpit noise picked up by a noise-cancelling boom mic, SNR in dB relative to the voice (RMS)
    'jet': dict(w=0.55, snr=(22, 36), slope=(-5.0, -2.5)),
    'turboprop': dict(w=0.15, snr=(16, 30), slope=(-5.0, -3.0)),
    'piston': dict(w=0.22, snr=(12, 24), slope=(-6.0, -3.0)),
    'heli': dict(w=0.08, snr=(10, 22), slope=(-6.0, -3.5)),
}


def scene_noise(n, rng, role, room_slope=(-5, -2)):
    """background picked up by the talker's microphone, unit RMS; returns (noise, label)"""
    if role != 'pilot':
        y = _colored(n, rng, rng.uniform(*room_slope))                      # control room ventilation / electronics
        if rng.random() < 0.3:
            y = y + rng.uniform(0.2, 0.6) * _colored(n, rng, -1) * (1 + 0.3 * _slow(n, rng, 1.5))
        return y / (np.std(y) + 1e-12), 'room'
    kinds = list(AIRCRAFT)
    ac = kinds[rng.choice(len(kinds), p=[AIRCRAFT[k]['w'] for k in kinds])]
    lo, hi = AIRCRAFT[ac]['slope']
    y = _colored(n, rng, rng.uniform(lo, hi))
    if ac == 'jet':                                                         # airflow + air conditioning
        y = y + rng.uniform(0.2, 0.6) * _colored(n, rng, rng.uniform(-1.5, 0))
    elif ac == 'turboprop':                                                 # propeller blade-passing tones
        y = y + rng.uniform(0.4, 1.2) * _tones(n, rng, rng.uniform(70, 110), 6, 0.65, 0.004)
    elif ac == 'piston':                                                    # engine firing harmonics
        y = y + rng.uniform(0.5, 1.4) * _tones(n, rng, rng.uniform(45, 95), 10, 0.75, 0.01)
    else:                                                                   # rotor: blade-passing modulation of the broadband
        frot = rng.uniform(14, 24)
        y = y * (1 + rng.uniform(0.25, 0.6) * np.sin(2 * np.pi * frot * np.arange(n) / FS + rng.uniform(0, 6.3)))
        y = y + rng.uniform(0.2, 0.6) * _tones(n, rng, rng.uniform(60, 90), 5, 0.6, 0.004)
    y = y * (1 + 0.08 * _slow(n, rng, 0.5))                                 # slow level drift (+-0.7 dB)
    return y / (np.std(y) + 1e-12), ac


def alc(x, rng, ratio, thr_db, att, rel):
    """feed-forward compressor on a smoothed RMS detector (attack/release in s); gain applies to voice + noise"""
    p = x ** 2
    aa, ar = np.exp(-1 / (att * FS)), np.exp(-1 / (rel * FS))
    # two-time-constant peak-ish RMS follower (fast up, slow down), vectorised as a max of two smoothers
    e_fast = lfilter([1 - aa], [1, -aa], p)
    e = np.maximum(e_fast, lfilter([1 - ar], [1, -ar], np.maximum(p, e_fast)))
    lvl = 10 * np.log10(e + 1e-10)
    over = np.maximum(lvl - thr_db, 0)
    g_db = -over * (1 - 1 / ratio)
    g_db = lfilter([1 - aa], [1, -aa], g_db)                                # smooth the gain itself (no zipper)
    return x * 10 ** (g_db / 20), float(-np.percentile(g_db, 5))


STYLES = {
    # ATCO2-like: volunteer SDR feeders, 16 kHz, white receiver hiss up to 8 kHz, tight cuts, peak-normalised files
    'atco2': dict(pre=(0.15, 0.0, 0.08), key_lead=(0.0, 0.12), key_tail=(0.0, 0.12), post=(0.35, 0.03, 0.15),
                  squelch=0.5, mute_pre=0.7, sq_tail=(0.02, 0.12),
                  cnr_pilot=(14, 46), cnr_atco=(18, 50), sdr=0.97, if_narrow=(3500, 6500), tx_hp=(250, 400), room_snr=(34, 54), presence=0.0,
                  mid=(0.8, 900, 1600, 1, 4), room_slope=(-5, -2), rx_lf=0.0, rumble=(0.008, 0.04), cshift=0.6, alaw=0.0,
                  tx_lp=(2800, 3600), rx_lp_narrow=(2800, 3600), couple_hz=((0.6, 1.0, 20), (30, 80)), rx_lp=True,
                  peak_norm=0.75, rms=(-16.5, 3.0), sr8k=0.03, hum=(0.3, -34, -2), bad=0.2, bad_cnr=(7, 15), bad_drive=(1.6, 2.6), scene_shift=-2.0,
                  # darker radio voice, as measured on real ATCO2 speech (ltas_check.py): (kind, Hz, dB mean, dB sd, Q)
                  voice_eq=(('pk', 350, 1.5, 1.0, 1.0), ('hs', 1500, -5.0, 1.2, 0), ('hs', 2600, -5.0, 1.0, 0))),
    # UWB-ATCC-like: ACC recorder at 8 kHz, squelch silence around the transmission; as hard to understand as ATCO2
    'uwb': dict(pre=(0.8, 0.03, 0.3), key_lead=(0.05, 0.3), key_tail=(0.05, 0.3), post=(0.8, 0.05, 0.35),
                squelch=1.0, mute_pre=1.0, sq_tail=(0.02, 0.15),
                cnr_pilot=(16, 44), cnr_atco=(22, 50), sdr=0.0, if_narrow=(4000, 7000), tx_hp=(300, 450), room_snr=(16, 32), presence=0.3,
                mid=(1.0, 800, 1400, 3, 6), room_slope=(-7, -4), rx_lf=0.7, rumble=(0.002, 0.015), cshift=0.8, alaw=0.6,
                tx_lp=(4500, 6000), rx_lp_narrow=(3600, 4200), couple_hz=((0.6, 1.0, 20), (40, 120)), rx_lp=False,
                peak_norm=0.0, rms=(-31.5, 3.8), sr8k=1.0, hum=(0.0, -40, -30), bad=0.3, bad_cnr=(5, 15), bad_drive=(1.6, 2.6),
                scene_shift=-3.0, drive_mul=1.5, clip_p=0.5,
                # continuous recorder / ACC line noise under the squelch (prob, dB below speech): real UWB keeps a
                # ~30 dB speech-to-floor range, the squelch alone left ~48 dB (run6 autopsy)
                floor=(0.7, -38.0, -24.0),
                # real UWB voices are much darker: more 300-600 Hz, far less 1.2-2.7 kHz (ltas_check.py);
                # run6 autopsy: still too much 3-3.8 kHz and < 300 Hz energy vs real UWB-train
                voice_eq=(('pk', 450, 2.5, 1.0, 0.9), ('pk', 1750, -9.5, 1.5, 0.9), ('hs', 2900, -0.5, 0.8, 0),
                          ('pk', 3400, -2.5, 1.0, 1.2), ('ls', 300, -3.0, 1.0, 0))),
}

# Domain-generalization ("wild") sub-profiles: intentionally diverge from ATCO2 and UWB so ASR models
# generalize to unseen receivers, VoIP/LiveATC streams, handheld overdrive, stepped-on heterodyne, and clean digital ATC.
WILD_SUBPROFILES = {
    # LiveATC / WebSDR / VoIP compressed stream (60 Hz US or 50 Hz EU hum, mu-law/narrowband tilt)
    'voip_stream': dict(
        w=0.30, pre=(0.5, 0.02, 0.25), key_lead=(0.02, 0.20), key_tail=(0.02, 0.20), post=(0.5, 0.03, 0.25),
        squelch=0.75, mute_pre=0.8, sq_tail=(0.02, 0.14),
        cnr_pilot=(14, 38), cnr_atco=(18, 44), sdr=0.5, if_narrow=(3200, 5800), tx_hp=(240, 420), room_snr=(24, 46),
        presence=0.25, mid=(0.7, 950, 1800, 1, 5), room_slope=(-6, -2.5), rx_lf=0.35, rumble=(0.005, 0.035), cshift=0.5,
        alaw=0.35, mulaw=0.45, tx_lp=(2700, 3800), rx_lp_narrow=(2700, 3800), couple_hz=((0.5, 1.0, 20), (30, 90)),
        rx_lp=True, peak_norm=0.4, rms=(-22.0, 4.5), sr8k=0.5, hum=(0.35, -36, -12), hum_hz=(50.0, 60.0),
        bad=0.2, bad_cnr=(8, 16), bad_drive=(1.5, 2.4), scene_shift=-2.0,
        lossy_codec=0.45, early_cut=0.12,
        voice_eq=(('pk', 500, 0.5, 2.0, 1.0), ('hs', 2000, -3.5, 2.5, 0)),
    ),
    # Handheld transceiver / weak distant aircraft / harsh mic overdrive
    'handheld_harsh': dict(
        w=0.25, pre=(0.4, 0.02, 0.2), key_lead=(0.01, 0.15), key_tail=(0.02, 0.18), post=(0.4, 0.02, 0.2),
        squelch=0.85, mute_pre=0.85, sq_tail=(0.03, 0.18),
        cnr_pilot=(7, 22), cnr_atco=(12, 30), sdr=0.2, if_narrow=(2600, 4500), tx_hp=(350, 550), room_snr=(14, 28),
        presence=0.4, mid=(0.9, 1000, 1700, 3, 7), room_slope=(-6, -3), rx_lf=0.5, rumble=(0.01, 0.05), cshift=0.85,
        alaw=0.4, mulaw=0.2, tx_lp=(2400, 3100), rx_lp_narrow=(2300, 3000), couple_hz=((0.4, 2.0, 25), (45, 140)),
        rx_lp=True, peak_norm=0.5, rms=(-20.0, 5.0), sr8k=0.65, hum=(0.2, -32, -10), hum_hz=(50.0, 60.0),
        bad=0.55, bad_cnr=(5, 13), bad_drive=(1.8, 3.0), scene_shift=-4.5, drive_mul=1.8, clip_p=0.75,
        squelch_chatter=0.35, early_cut=0.15,
        voice_eq=(('pk', 1300, 3.5, 2.0, 1.1), ('hs', 2400, -6.5, 2.0, 0)),
    ),
    # Stepped-on / double transmission with physical RF co-channel heterodyne beat whistle
    'heterodyne': dict(
        w=0.20, pre=(0.4, 0.02, 0.2), key_lead=(0.02, 0.15), key_tail=(0.02, 0.18), post=(0.5, 0.03, 0.25),
        squelch=0.7, mute_pre=0.75, sq_tail=(0.02, 0.14),
        cnr_pilot=(12, 34), cnr_atco=(16, 40), sdr=0.6, if_narrow=(3200, 5500), tx_hp=(260, 420), room_snr=(20, 40),
        presence=0.2, mid=(0.8, 900, 1600, 1.5, 4.5), room_slope=(-5.5, -2.5), rx_lf=0.3, rumble=(0.008, 0.04),
        cshift=0.75, alaw=0.3, mulaw=0.0, tx_lp=(2800, 3800), rx_lp_narrow=(2800, 3800),
        couple_hz=((0.6, 1.0, 20), (35, 100)), rx_lp=True, peak_norm=0.5, rms=(-21.0, 4.5), sr8k=0.4,
        hum=(0.15, -35, -15), bad=0.3, bad_cnr=(7, 15), bad_drive=(1.5, 2.4), scene_shift=-2.5,
        heterodyne=0.95,
        voice_eq=(('pk', 420, 1.5, 1.5, 1.0), ('hs', 1800, -4.5, 2.0, 0)),
    ),
    # Modern digital VHF / ED-137 IP intercom / clean wideband headset (prevents overfitting to heavy noise)
    'clean_digital': dict(
        w=0.25, pre=(0.3, 0.02, 0.18), key_lead=(0.01, 0.10), key_tail=(0.01, 0.12), post=(0.3, 0.02, 0.18),
        squelch=0.4, mute_pre=0.6, sq_tail=(0.01, 0.08),
        cnr_pilot=(28, 55), cnr_atco=(34, 60), sdr=0.95, if_narrow=(5000, 7200), tx_hp=(160, 280), room_snr=(36, 58),
        presence=0.1, mid=(0.4, 900, 1800, 0.5, 2.5), room_slope=(-5, -2), rx_lf=0.0, rumble=(0.001, 0.01),
        cshift=0.2, alaw=0.0, mulaw=0.0, tx_lp=(3800, 5200), rx_lp_narrow=(3800, 5200),
        couple_hz=((0.8, 1.0, 15), (20, 50)), rx_lp=False, peak_norm=0.8, rms=(-18.0, 3.0), sr8k=0.0,
        hum=(0.05, -42, -28), bad=0.05, bad_cnr=(16, 24), bad_drive=(1.2, 1.6), scene_shift=2.0,
        drive_mul=0.65, clip_p=0.1,
        voice_eq=(('hs', 2600, -1.5, 1.5, 0),),
    ),
}


_DEC = {}


def _dec2(y, fc):
    """16 kHz -> 8 kHz like an 8 kHz recorder: flat to ~3.8 kHz, steep anti-alias at the cut (511-tap FIR)"""
    key = int(fc / 20)
    if key not in _DEC:
        from scipy.signal import firwin
        _DEC[key] = firwin(511, key * 20, fs=FS, window=('kaiser', 8.0))
    h = _DEC[key]
    z = np.convolve(y, h, mode='full')[255:255 + len(y)]
    return z[::2]


def _alaw(y, A=87.6):
    """G.711 A-law, 8-bit codes, encode then decode"""
    ax = np.minimum(np.abs(y), 1.0)
    c = np.where(ax < 1 / A, A * ax / (1 + np.log(A)), (1 + np.log(np.maximum(A * ax, 1e-12))) / (1 + np.log(A)))
    c = np.round(c * 127) / 127
    ex = np.where(c < 1 / (1 + np.log(A)), c * (1 + np.log(A)) / A, np.exp(c * (1 + np.log(A)) - 1) / A)
    return np.sign(y) * ex


def _mulaw(y, mu=255.0):
    """G.711 mu-law (North America / VoIP feeds), 8-bit codes, encode then decode"""
    ax = np.minimum(np.abs(y), 1.0)
    c = np.log1p(mu * ax) / np.log1p(mu)
    c = np.round(c * 127) / 127
    ex = (np.expm1(c * np.log1p(mu))) / mu
    return np.sign(y) * ex


def _lossy_codec(y, rng):
    """Encode/decode through real low-bitrate LiveATC/VoIP lossy codecs (MP3 or Opus) via ffmpeg.

    Returns (audio, codec_label) or (y, None) gracefully if ffmpeg/codec is unavailable.
    """
    if not _FFMPEG_BIN or len(y) < 1600:
        return y, None
    kind = 'mp3' if rng.random() < 0.65 else 'opus'
    br = str(rng.choice(['16k', '24k', '32k'] if kind == 'mp3' else ['12k', '16k', '24k']))
    pcm = (np.clip(y, -1.0, 1.0) * 32767).astype('<i2').tobytes()
    enc_cmd = (
        [_FFMPEG_BIN, '-loglevel', 'error', '-f', 's16le', '-ar', str(FS), '-ac', '1', '-i', 'pipe:0',
         '-c:a', 'libmp3lame', '-b:a', br, '-f', 'mp3', 'pipe:1']
        if kind == 'mp3' else
        [_FFMPEG_BIN, '-loglevel', 'error', '-f', 's16le', '-ar', str(FS), '-ac', '1', '-i', 'pipe:0',
         '-c:a', 'libopus', '-b:a', br, '-application', 'voip', '-f', 'ogg', 'pipe:1']
    )
    dec_fmt = 'mp3' if kind == 'mp3' else 'ogg'
    try:
        p1 = subprocess.run(enc_cmd, input=pcm, capture_output=True, timeout=15)
        if p1.returncode != 0 or not p1.stdout:
            return y, None
        p2 = subprocess.run(
            [_FFMPEG_BIN, '-loglevel', 'error', '-f', dec_fmt, '-i', 'pipe:0',
             '-f', 's16le', '-ar', str(FS), '-ac', '1', 'pipe:1'],
            input=p1.stdout, capture_output=True, timeout=15,
        )
        if p2.returncode != 0 or not p2.stdout:
            return y, None
        out = np.frombuffer(p2.stdout, dtype='<i2').astype(np.float64) / 32767.0
        if len(out) >= len(y):
            out = out[:len(y)]
        else:
            out = np.pad(out, (0, len(y) - len(out)))
        return out, f'{kind}_{br}'
    except Exception:
        return y, None


class Channel:
    def __init__(self, style='atco2', tilt=None, subprofile=None):
        self.style = style
        self.subprofile = subprofile
        self.P = None if style == 'wild' else STYLES[style]
        self.tilt = tilt  # optional (low_shelf_db, high_shelf_db) sampler calibrated on real data

    def _pick_params(self, rng):
        if self.style != 'wild':
            return self.P, None
        if self.subprofile is not None:
            return WILD_SUBPROFILES[self.subprofile], self.subprofile
        names = list(WILD_SUBPROFILES)
        w = np.array([WILD_SUBPROFILES[k]['w'] for k in names], dtype=np.float64)
        w /= w.sum()
        pick = names[int(rng.choice(len(names), p=w))]
        return WILD_SUBPROFILES[pick], pick

    def noise_only(self, dur_s, rng):
        """Generate realistic VHF radio noise / squelch-burst negative clip (zero speech, text='')."""
        P, sub = self._pick_params(rng)
        n = max(1600, int(float(dur_s) * FS))
        info = {'style': self.style, 'noise_only': True}
        if sub is not None:
            info['subprofile'] = sub
        # Brief carrier squelch open/close burst + receiver RF hiss + coupling thump
        b_len = int(rng.uniform(0.12, min(0.8, dur_s * 0.7)) * FS)
        b0 = int(rng.uniform(0, max(1, n - b_len)))
        b1 = min(n, b0 + b_len)
        car = np.zeros(n, dtype=np.float64)
        if rng.random() < 0.7:
            car[b0:b1] = 1.0
        cnr = rng.uniform(6.0, 24.0)
        sigma = 10 ** (-cnr / 20) / np.sqrt(2)
        r = car + sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        if rng.random() >= P['sdr']:
            sos = _sos('low', rng.uniform(*P['if_narrow']), 4)
            r = sosfilt(sos, r.real) + 1j * sosfilt(sos, r.imag)
        det = np.abs(r)
        y = lfilter([1, -1], [1, -np.exp(-2 * np.pi * rng.uniform(10, 60) / FS)], det)
        if rng.random() < P['squelch']:
            gate = np.zeros(n, dtype=np.float64)
            tail = int(rng.uniform(*P['sq_tail']) * FS)
            gate[b0:min(n, b1 + tail)] = 1.0
            k_sq = min(48, n)
            w_sq = np.hanning(k_sq)
            gate = np.convolve(gate, w_sq / (w_sq.sum() + 1e-12), mode='same')[:n]
            y = y * gate
        y = y / (np.abs(y).max() + 1e-9) * 10 ** (rng.uniform(-34, -18) / 20)
        y = y + rng.standard_normal(n) * 10 ** (rng.uniform(-76, -62) / 20)
        return np.clip(y, -0.98, 0.98).astype(np.float32), info

    def __call__(self, speech, rng, role='pilot', interferer=None):
        P, sub = self._pick_params(rng)
        info = {'style': self.style}
        if sub is not None:
            info['subprofile'] = sub
        bad = rng.random() < P.get('bad', 0.0)          # weak / over-driven / fading transmission (real tail)
        if bad:
            info['bad'] = True
        x = np.asarray(speech, dtype=np.float64)
        if x.size == 0:
            raise ValueError('speech must be non-empty')
        x = x / (np.sqrt(np.mean(x ** 2)) + 1e-9) * 0.1                      # speech at -20 dBFS RMS
        n_sp = len(x)
        # ---------------- timeline
        key_lead = rng.uniform(*P['key_lead'])
        key_tail = rng.uniform(*P['key_tail'])
        pre = rng.uniform(P['pre'][1], P['pre'][2]) if rng.random() < P['pre'][0] else 0.0
        post = rng.uniform(P['post'][1], P['post'][2]) if rng.random() < P['post'][0] else 0.0
        a, b, c, d = (int(v * FS) for v in (pre, key_lead, key_tail, post))
        N = a + b + n_sp + c + d
        on0, on1 = a, a + b + n_sp + c
        s0 = a + b
        if rng.random() < 0.2:                       # carrier comes up 30-150 ms after the first sound
            late = int(rng.uniform(0.03, 0.15) * FS)
            on0 = min(s0 + late, s0 + n_sp // 4)
            info['late_key_ms'] = int((on0 - s0) / FS * 1000)
        if rng.random() < P.get('early_cut', 0.0) and n_sp > int(0.4 * FS):  # premature PTT release near end
            early = int(rng.uniform(0.03, 0.09) * FS)
            on1 = max(s0 + n_sp - min(early, n_sp // 6), on0 + 160)
            info['early_cut_ms'] = int((s0 + n_sp - on1) / FS * 1000)
        info.update(pre=round(pre, 3), key_lead=round(key_lead, 3), key_tail=round(key_tail, 3), post=round(post, 3))
        # ---------------- talker: voice + background, only while the PTT is pressed
        mic = np.zeros(N)
        mic[s0:s0 + n_sp] = x
        if rng.random() < 0.35:
            bl = int(rng.uniform(0.15, 0.35) * FS)
            gap = int(rng.uniform(0.03, 0.12) * FS)
            b1 = s0 - gap
            b0 = max(on0, b1 - bl)
            if b1 - b0 > 400:
                L = b1 - b0
                br = sosfilt(_sos('band', (rng.uniform(350, 600), rng.uniform(2200, 4000)), 2), rng.standard_normal(L))
                br = _peak(br, rng.uniform(900, 1800), rng.uniform(3, 8), 1.5)
                t = np.linspace(0, 1, L)
                envb = np.sin(np.pi * np.clip(t / 0.4, 0, 1) / 2) * np.cos(np.pi * np.clip((t - 0.4) / 0.6, 0, 1) / 2)
                mic[b0:b1] += br / (np.std(br) + 1e-9) * envb * 0.1 * 10 ** (-rng.uniform(18, 30) / 20)
                info['breath'] = round(L / FS, 2)
        bg, scene = scene_noise(on1 - on0, rng, role, P['room_slope'])
        lo_snr, hi_snr = (AIRCRAFT[scene]['snr'] if role == 'pilot' else P['room_snr'])
        snr = rng.uniform(lo_snr, hi_snr) + (P.get('scene_shift', 0.0) if role == 'pilot' else 0.0)   # louder cockpits per style
        mic[on0:on1] += bg * 0.1 * 10 ** (-snr / 20)
        info.update(scene=scene, scene_snr=round(snr, 1))
        # boom microphone
        mic = sosfilt(_sos('high', rng.uniform(120, 300), 2), mic)
        mic = _peak(mic, rng.uniform(1200, 2800), rng.uniform(2, 7), rng.uniform(0.7, 1.4))
        for _ in range(rng.choice([0, 1, 1, 2])):
            mic = _peak(mic, rng.uniform(500, 2500), rng.uniform(2, 6), rng.uniform(1.5, 3.0))
        pm, f_lo, f_hi, g_lo, g_hi = P['mid']
        if rng.random() < pm:
            mic = _peak(mic, rng.uniform(f_lo, f_hi), rng.uniform(g_lo, g_hi), rng.uniform(0.7, 1.0))
        if rng.random() < P['presence']:
            mic = _peak(mic, rng.uniform(2600, 3400), rng.uniform(1, 4), rng.uniform(0.8, 1.5))
        # spectral balance measured on real speech (ltas_check.py): real radio voices are darker, less 1.3-3.7 kHz
        for kind, f0, g_mu, g_sd, q in P.get('voice_eq', ()):
            g = rng.normal(g_mu, g_sd)
            f0 = f0 * rng.uniform(0.85, 1.15)
            mic = _shelf(mic, f0, g, kind == 'hs') if kind in ('hs', 'ls') else _peak(mic, f0, g, q)
        # transmitter speech processor: ALC on voice + background (pumping), then a soft clipper
        if role == 'pilot' or rng.random() < 0.7:
            ratio = rng.uniform(3, 10) if role == 'pilot' else rng.uniform(2, 5)
            att, rel = rng.uniform(0.002, 0.008), rng.uniform(0.08, 0.3)
            thr = -20 - rng.uniform(4, 14)                                  # dB re the -20 dBFS voice RMS
            mic, gr = alc(mic, rng, ratio, thr, att, rel)
            info.update(alc_ratio=round(ratio, 1), alc_release=round(rel, 3), alc_gr_db=round(gr, 1))
        seg = mic[on0:on1]
        mic = mic / (np.percentile(np.abs(seg), 99.9) + 1e-9)
        drive = (rng.uniform(2.0, 6.0) if role == 'pilot' else rng.uniform(1.5, 3.5)) * P.get('drive_mul', 1.0)
        if bad:
            drive *= rng.uniform(*P.get('bad_drive', (1.3, 2.0)))
        bias = rng.uniform(0, 0.25)
        mic = np.tanh(drive * (mic + bias)) - np.tanh(drive * bias)
        mic = mic / (np.abs(mic[on0:on1]).max() + 1e-9)
        if rng.random() < (0.7 if bad else P.get('clip_p', 0.35)):
            lim = rng.uniform(0.45, 0.75) if bad else rng.uniform(0.6, 0.88)
            mic = np.clip(mic, -lim, lim) / lim
            info['hard_clip'] = round(lim, 2)
        info['clip_drive'] = round(drive, 2)
        info['clip_bias'] = round(bias, 2)
        # transmitter audio filter
        hp_tx, lp_tx = rng.uniform(*P['tx_hp']), rng.uniform(*P['tx_lp'])
        mic = sosfilt(_sos('high', hp_tx, 2), mic)
        mic = sosfilt(_sos('low', min(lp_tx, 7000), 4 if self.style == 'uwb' else 6), mic)
        mic = mic / (np.abs(mic[on0:on1]).max() + 1e-9)
        info['tx_band'] = (int(hp_tx), int(lp_tx))
        # ---------------- AM transmitter + propagation
        m = rng.uniform(0.75, 0.98) if rng.random() < 0.85 else rng.uniform(0.98, 1.15)
        car = np.zeros(N)
        L = on1 - on0
        up = max(1, int(rng.uniform(0.002, 0.015) * FS)); dn = max(1, int(rng.uniform(0.001, 0.01) * FS))
        car[on0:on1] = np.minimum(1, np.arange(L) / up) * np.minimum(1, (L - np.arange(L)) / dn)
        if role == 'pilot':
            fade_db = rng.uniform(0, 2.5)
            car *= 10 ** (fade_db * _slow(N, rng, rng.uniform(0.2, 2.0)) / 20)
            info['fade_db'] = round(fade_db, 2)
            if rng.random() < (0.6 if bad else 0.15):    # 1-2 deep fades of 60-300 ms (1-3 when bad)
                for _ in range(rng.choice([1, 2, 3] if bad else [1, 1, 2])):
                    fl = int(rng.uniform(0.06, 0.3) * FS)
                    f0 = int(rng.uniform(on0, max(on0 + 1, on1 - fl)))
                    depth = 10 ** (-rng.uniform(8, 20) / 20)
                    w = np.hanning(fl)
                    car[f0:f0 + fl] *= 1 - (1 - depth) * w[:len(car[f0:f0 + fl])]
                info['deep_fade'] = True
        rumble = rng.uniform(*P['rumble'])
        car = car * (1 + rumble * _slow(N, rng, rng.uniform(4, 40)))
        info['rumble'] = round(rumble, 4)
        cs = 0.0
        if rng.random() < P['cshift']:
            cs = rng.uniform(0.03, 0.2)
            syl = sosfilt(_sos('low', rng.uniform(8, 25), 2), np.abs(mic))
            mic = mic + cs * syl / (np.max(syl[on0:on1]) + 1e-9)
        info['carrier_shift'] = round(cs, 3)
        env = car * np.maximum(1 + m * mic, 0)                               # over-modulation clips at zero
        info['mod_index'] = round(m, 2)
        cnr = rng.uniform(*P['cnr_pilot']) if role == 'pilot' else rng.uniform(*P['cnr_atco'])
        if bad:
            cnr = rng.uniform(*P.get('bad_cnr', (12, 20)))
        sigma = 10 ** (-cnr / 20) / np.sqrt(2)
        r = env + sigma * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
        # Physical co-channel heterodyne (stepped-on double transmission): interfering carrier (+ optional 2nd voice)
        if rng.random() < P.get('heterodyne', 0.0) and (on1 - on0) > int(0.3 * FS):
            hlen = int(rng.uniform(0.20, 0.65) * (on1 - on0))
            h0 = int(rng.uniform(on0, max(on0 + 1, on1 - hlen)))
            h1 = min(N, h0 + hlen)
            hl = h1 - h0
            f_beat = rng.uniform(350.0, 1900.0)
            drift = 1.0 + rng.uniform(0.002, 0.02) * _slow(hl, rng, 1.5)
            ph = 2 * np.pi * np.cumsum(f_beat * drift) / FS + rng.uniform(0, 2 * np.pi)
            amp = rng.uniform(0.18, 0.55)
            ramp = np.minimum(1.0, np.arange(hl) / max(1, int(0.015 * FS))) * np.minimum(
                1.0, (hl - np.arange(hl)) / max(1, int(0.015 * FS))
            )
            int_env = 1.0
            if interferer is not None and len(interferer) > 400:
                xi = np.asarray(interferer, dtype=np.float64)
                if len(xi) < hl:
                    xi = np.tile(xi, int(np.ceil(hl / len(xi))))[:hl]
                else:
                    off = int(rng.integers(0, len(xi) - hl + 1))
                    xi = xi[off:off + hl]
                xi = sosfilt(_sos('band', (300, 3200), 2), xi)
                xi = xi / (np.percentile(np.abs(xi), 99.5) + 1e-9)
                int_env = np.maximum(1.0 + rng.uniform(0.55, 0.90) * xi, 0.0)
                amp = min(amp, rng.uniform(0.22, 0.48))  # keep primary voice dominant for clean label
                info['crosstalk'] = True
            r[h0:h1] += amp * ramp * int_env * np.exp(1j * ph)
            info['heterodyne_hz'] = round(f_beat, 1)
        info['cnr'] = round(cnr, 1)
        # ---------------- receiver
        sdr = rng.random() < P['sdr']
        if not sdr:
            sos = _sos('low', rng.uniform(*P['if_narrow']), 4)
            r = sosfilt(sos, r.real) + 1j * sosfilt(sos, r.imag)
        det = np.abs(r)
        # carrier-driven AGC: fast attack, slow release, maximum gain limited (no carrier -> loud hiss)
        att, rel = np.exp(-1 / (rng.uniform(0.002, 0.01) * FS)), np.exp(-1 / (rng.uniform(0.15, 0.8) * FS))
        sm = lfilter([1 - att], [1, -att], det)
        lvl = np.maximum(sm, lfilter([1 - rel], [1, -rel], sm))
        floor = sigma * np.sqrt(np.pi / 2) * rng.uniform(2.0, 8.0)
        y = det / np.maximum(lvl, floor)
        # coupling capacitor: removes the carrier DC; key-up / key-down steps become thumps
        (p_low, lo_a, lo_b), hi_rng = P['couple_hz']
        fc = rng.uniform(lo_a, lo_b) if rng.random() < p_low else rng.uniform(*hi_rng)
        y = lfilter([1, -1], [1, -np.exp(-2 * np.pi * fc / FS)], y)
        info['couple_hz'] = round(fc, 1)
        if not sdr and P['rx_lp']:
            y = sosfilt(_sos('low', min(rng.uniform(*P['rx_lp_narrow']), 7000), 4), y)
        info['receiver'] = 'sdr' if sdr else 'narrow'
        ph, h_lo, h_hi = P.get('hum', (0.0, -40, -30))
        if rng.random() < ph:                       # receiver / recorder mains hum (ground loop): 50/60 Hz + harmonics
            t = np.arange(N) / FS
            base_hz = float(rng.choice(P.get('hum_hz', (50.0,))))
            f_m = base_hz * rng.uniform(0.995, 1.005)
            hum = sum(rng.uniform(0.2, 1.0) * k ** -rng.uniform(0.3, 1.2) * np.sin(2 * np.pi * f_m * k * t + rng.uniform(0, 6.3))
                      for k in range(1, 7))
            hum = hum + 0.3 * sosfilt(_sos('low', rng.uniform(80, 160), 2), rng.standard_normal(N)) * np.std(hum)
            y = y + hum / (np.std(hum) + 1e-12) * np.std(y[s0:s0 + n_sp]) * 10 ** (rng.uniform(h_lo, h_hi) / 20)
            info['hum'] = True
        if rng.random() < P['rx_lf']:
            lf = sosfilt(_sos('low', rng.uniform(120, 250), 2), _colored(N, rng, -3))
            y = y + lf / (np.std(lf) + 1e-12) * np.std(y[s0:s0 + n_sp]) * 10 ** (-rng.uniform(29, 39) / 20)
            info['rx_lf'] = True
        # squelch: opens with the carrier, closes after a short noise tail (+ optional weak-carrier chatter)
        if rng.random() < P['squelch']:
            gate = np.ones(N)
            tail = int(rng.uniform(*P['sq_tail']) * FS)
            gate[on1 + tail:] = 0
            if rng.random() < P['mute_pre']:
                gate[:max(0, on0 + int(rng.uniform(0.005, 0.03) * FS))] = 0
            if bad and rng.random() < P.get('squelch_chatter', 0.0) and (on1 - on0) > int(0.5 * FS):
                n_drops = int(rng.choice([1, 2, 3]))
                for _ in range(n_drops):
                    dl = int(rng.uniform(0.025, 0.065) * FS)
                    d0 = int(rng.uniform(on0 + 800, max(on0 + 801, on1 - dl - 400)))
                    gate[d0:min(on1, d0 + dl)] = 0.0
                info['squelch_chatter'] = n_drops
            k_sq = min(48, N)
            if k_sq >= 3:
                w_sq = np.hanning(k_sq)
                gate = np.convolve(gate, w_sq / (w_sq.sum() + 1e-12), mode='same')[:N]
            y = y * gate
            info['squelch'] = True
        fl = P.get('floor')
        if fl and rng.random() < fl[0]:
            nz = sosfilt(_sos('low', rng.uniform(3300, 3900), 4), _colored(N, rng, rng.uniform(-4.5, -1.5)))
            y = y + nz / (np.std(nz) + 1e-12) * np.std(y[s0:s0 + n_sp]) * 10 ** (rng.uniform(fl[1], fl[2]) / 20)
            info['floor'] = True
        # ---------------- recorder
        if self.tilt is not None:
            lsd, hsd = self.tilt(rng)
            y = _shelf(y, 250, lsd, False)
            y = _shelf(y, 2000, hsd, True)
            info['eq'] = (round(lsd, 1), round(hsd, 1))
        y = y / (np.percentile(np.abs(y[s0:s0 + n_sp]), 99.7) + 1e-9)
        y = y + rng.standard_normal(N) * 10 ** (rng.uniform(-80, -64) / 20)  # recorder self-noise (no true digital silence)
        sp = np.abs(y[s0:s0 + n_sp])
        ref_pk = np.percentile(sp, 99.7) if len(sp) > 100 else np.abs(y).max()
        y = y / (ref_pk + 1e-9) * 0.9
        peak_norm = rng.random() < P['peak_norm']
        rms_db = rng.normal(*P['rms'])
        alaw = rng.random() < P['alaw']
        mulaw = (not alaw) and (rng.random() < P.get('mulaw', 0.0))

        def level(v):                       # file level: peak-normalised (ATCO2) or a recorder RMS (UWB)
            if peak_norm:
                return v / (np.abs(v).max() + 1e-9) * 0.9
            v = v * 10 ** (rms_db / 20) / (np.sqrt(np.mean(v ** 2)) + 1e-9)
            pk = np.abs(v).max()
            return v * 0.98 / pk if pk > 0.98 else v

        if rng.random() < P['sr8k']:
            # 8 kHz recorder: anti-alias, 8 kHz samples, G.711 A-law/mu-law on those samples, then the 16 kHz copy
            # (codec noise now stays below 4 kHz, as in a real 8 kHz file played at 16 kHz)
            y8 = level(_dec2(y, rng.uniform(3880, 3940)))
            if alaw:
                y8 = _alaw(y8)
                info['recorder'] = 'g711a'
            elif mulaw:
                y8 = _mulaw(y8)
                info['recorder'] = 'g711u'
            y = soxr.resample(y8, 8000, 16000, quality='VHQ')[:N]   # clean 2x copy: no images above 4 kHz
            pk = np.abs(y).max()
            if pk > 0.99:
                y = y * 0.98 / pk
            info['sr_origin'] = 8000
        else:
            y = level(y)
            if alaw:
                y = _alaw(y)
                info['recorder'] = 'g711a'
            elif mulaw:
                y = _mulaw(y)
                info['recorder'] = 'g711u'
        if rng.random() < P.get('lossy_codec', 0.0):
            y, cname = _lossy_codec(y, rng)
            if cname is not None:
                info['codec'] = cname
        info['speech_span'] = (round(s0 / FS, 3), round((s0 + n_sp) / FS, 3))
        return y.astype(np.float32), info
