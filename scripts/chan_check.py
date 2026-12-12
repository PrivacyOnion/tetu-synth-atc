"""Channel-only check: render every clean test voice through radio4 (2 seeds each) and compare the noise and speech
spectra band by band with real ATCO2 / UWB clips (levels relative to the 300-2600 Hz speech level), plus the
energy above 4 kHz. usage: chan_check.py [hf_boost_db ...]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../tsa")))
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import os, sys, io, glob, json
import numpy as np, soundfile as sf, pandas as pd
from scipy.signal import resample_poly
import paths as P
import radio4 as R4
from noise_shape import shape, edges, dec

clean = sorted(glob.glob(os.path.join(P.iter_dir('v4.8'), 'clean', '*.wav')) + glob.glob(os.path.join(P.iter_dir('v5.0'), 'clean', '*fr*.wav')))
if not clean:
    clean = sorted(glob.glob(os.path.join(P.iter_dir('enbank'), 'clean', '*.wav')))
if not clean:
    raise FileNotFoundError(f'No clean reference WAVs found in {P.ITER_DIR} (expected v4.8/clean or enbank/clean)')
real = {}
for name, f in [('atco2', P.eval_parquet('atco2')), ('uwb', P.eval_parquet('uwb'))]:
    d = pd.read_parquet(f).sample(200, random_state=2)
    r = [shape(dec(a['audio'])) for _, a in d.iterrows()]
    r = [x for x in r if x]
    real[name] = (np.median([x[0] for x in r], 0), np.median([x[1] for x in r], 0))


def synth(style):
    ch = R4.Channel(style=style)
    out = []
    for k, f in enumerate(clean):
        y, _ = sf.read(f, dtype='float32')
        role = 'pilot' if '_pilot' in os.path.basename(f) else 'atco'
        for s in range(2):
            z, _ = ch(y, np.random.default_rng([k, s, 77]), role=role)
            sh = shape(z.astype(np.float64))
            if sh:
                out.append(sh)
    return np.median([x[0] for x in out], 0), np.median([x[1] for x in out], 0)


print('band(Hz)            ' + ' '.join(f'{a:>5}' for a in edges[:-1]))
res = {}
for st in ('atco2', 'uwb'):
    syn = synth(st)
    res[st] = dict(real_noise=real[st][0].tolist(), syn_noise=syn[0].tolist(), real_sp=real[st][1].tolist(), syn_sp=syn[1].tolist())
    for kind, i in (('noise', 0), ('speech', 1)):
        print(f'{st:5} {kind:6} real    ' + ' '.join(f'{v:5.1f}' for v in real[st][i]))
        print(f'{st:5} {kind:6} synth   ' + ' '.join(f'{v:5.1f}' for v in syn[i]))
        print(f'{st:5} {kind:6} diff    ' + ' '.join(f'{b - a:5.1f}' for a, b in zip(real[st][i], syn[i])))
os.makedirs(P.ITER_DIR, exist_ok=True)
P.write_json(os.path.join(P.ITER_DIR, 'chan_check.json'), res)
