"""Time stretching for speech (speed up without changing pitch) through ffmpeg.
engine 'atempo' = ffmpeg WSOLA (v5.0) ; 'rb' = Rubber Band with speech settings (formants kept, short window,
smooth transients) ; 'rbq' = Rubber Band, standard window, pitch quality mode."""
import subprocess
import numpy as np

RB = {
    'rb': 'transients=smooth:detector=soft:window=short:formant=preserved:phase=laminar',
    'rbq': 'transients=mixed:detector=compound:window=standard:formant=preserved:pitchq=quality',
    'rbc': 'transients=crisp:detector=compound:window=standard:formant=preserved',
}


def _atempo_chain(factor):
    f = float(factor)
    if not np.isfinite(f) or f <= 0:
        raise ValueError(f'atempo factor must be finite and > 0, got {factor}')
    parts = []
    while f > 2.0:
        parts.append('atempo=2.0000')
        f /= 2.0
    while f < 0.5:
        parts.append('atempo=0.5000')
        f /= 0.5
    parts.append(f'atempo={f:.4f}')
    return ','.join(parts)


def stretch(y, factor, engine='rb', sr=16000):
    """factor > 1 = faster"""
    f = float(factor)
    if not np.isfinite(f) or f <= 0:
        raise ValueError(f'stretch factor must be finite and > 0, got {factor}')
    if engine != 'atempo' and engine not in RB:
        raise ValueError(f'Unsupported stretch engine: {engine}')
    if abs(f - 1) < 0.01:
        return np.asarray(y, np.float32)
    pcm = (np.clip(y, -1, 1) * 32767).astype('<i2').tobytes()
    flt = _atempo_chain(f) if engine == 'atempo' else f'rubberband=tempo={f:.4f}:{RB[engine]}'
    p = subprocess.run(['ffmpeg', '-loglevel', 'error', '-f', 's16le', '-ar', str(sr), '-ac', '1', '-i', 'pipe:0',
                        '-filter:a', flt, '-f', 's16le', '-ar', str(sr), '-ac', '1', 'pipe:1'],
                       input=pcm, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode(errors='replace')[:300])
    return np.frombuffer(p.stdout, dtype='<i2').astype(np.float32) / 32767
