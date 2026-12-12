"""Long-term speech spectrum (loud frames, 200 Hz bands, re the 300-2600 Hz level): real clips vs synthetic English
through radio4, for one style. A brighter synthetic spectrum (more 1.3-2.7 kHz) is easier to understand than the real one.
usage: ltas_check.py STYLE ['{"param": value}']"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../tsa")))
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import os, sys, io, json
import numpy as np, soundfile as sf, pandas as pd, soxr
import paths as P
import radio4 as R4, metrics4 as M

STYLE = sys.argv[1]
OV = json.loads(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else {}
BANDS = list(range(100, 3900, 200))


def ltas(x):
    P = M.stft_pow(x)
    sp = M.band_db(P, 300, 2600)
    lo, hi = np.percentile(sp, 10), np.percentile(sp, 95)
    loud = sp > lo + 0.75 * (hi - lo)
    ref = np.median(M.band_db(P[loud], 300, 2600))
    return [np.median(M.band_db(P[loud], f, f + 200)) - ref for f in BANDS]


f = P.eval_parquet(STYLE)
real = []
for _, a in pd.read_parquet(f).sample(150, random_state=5).iterrows():
    y, sr = sf.read(io.BytesIO(a['audio']['bytes']), dtype='float64')
    if y.ndim > 1:
        y = y.mean(1)
    real.append(ltas(soxr.resample(y, sr, 16000, quality='VHQ') if sr != 16000 else y))
if STYLE == 'wild':
    ch = R4.Channel(style='wild')
else:
    cfg = dict(R4.STYLES[STYLE])
    cfg.update({k: (tuple(map(tuple, v)) if (isinstance(v, list) and v and isinstance(v[0], list)) else (tuple(v) if isinstance(v, list) else v))
                for k, v in OV.items()})
    R4.STYLES['_d'] = cfg
    ch = R4.Channel(style='_d')
    ch.style = STYLE
enbank = P.iter_dir('enbank')
bank = P.read_json(os.path.join(enbank, 'meta.json'))
syn = []
for k, m in enumerate(bank):
    y, _ = sf.read(os.path.join(enbank, 'clean', f"{m['name']}.wav"), dtype='float32')
    z, _ = ch(y, np.random.default_rng([k, 0, 4242]), role=m['role'])
    syn.append(ltas(z.astype(np.float64)))
r, s = np.median(real, 0), np.median(syn, 0)
print(STYLE, json.dumps(OV))
print('Hz     ' + ' '.join(f'{b:5d}' for b in BANDS))
print('real   ' + ' '.join(f'{v:5.1f}' for v in r))
print('synth  ' + ' '.join(f'{v:5.1f}' for v in s))
print('r - s  ' + ' '.join(f'{a - b:5.1f}' for a, b in zip(r, s)))
print('mean |r-s| 300-3700:', round(float(np.mean(np.abs((r - s)[1:]))), 2))
