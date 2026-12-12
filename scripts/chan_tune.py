"""Channel calibration against real clips: noise between words (300-2500 Hz, re speech), low-frequency excess,
and DNSMOS (SIG/BAK/OVRL) as distributions (p10/p50/p90), real vs synthetic.
usage: chan_tune.py STYLE '{"cnr_pilot": [20, 46], ...}' ['{"jet": [24, 42], ...}']   (overrides are optional)"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../tsa")))
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import sys, io, os, glob, json
import numpy as np, soundfile as sf, pandas as pd, soxr
import paths as P
import radio4 as R4
from noise_shape import shape, edges
from speechmos import dnsmos

STYLE = sys.argv[1]
OV = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
OVA = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
mid = [i for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])) if 300 <= a and b <= 2500]


def stats(x):
    sh = shape(x)
    xm = np.clip(x, -1, 1).astype(np.float32)
    if len(xm) < 16000:
        xm = np.pad(xm, (0, 16000 - len(xm)))
    q = dnsmos.run(xm, sr=16000)
    out = dict(sig=float(q['sig_mos']), bak=float(q['bak_mos']), ovrl=float(q['ovrl_mos']))
    if sh:
        nm = float(np.mean([sh[0][i] for i in mid]))
        out.update(noise=nm, lf=float(sh[0][0] - nm))
    return out


os.makedirs(P.ITER_DIR, exist_ok=True)
real = []
if STYLE in ('atco2', 'uwb'):
    cache = os.path.join(P.ITER_DIR, f'real_chan_{STYLE}.json')
    if os.path.exists(cache):
        real = P.read_json(cache)
    else:
        f = P.eval_parquet(STYLE)
        df = pd.read_parquet(f)
        d = df.sample(min(200, len(df)), random_state=2)
        for _, a in d.iterrows():
            y, sr = sf.read(io.BytesIO(a['audio']['bytes']), dtype='float64')
            if y.ndim > 1:
                y = y.mean(1)
            if sr != 16000:
                y = soxr.resample(y, sr, 16000, quality='VHQ')
            if len(y) < 8000:
                continue
            real.append(stats(y))
        P.write_json(cache, real)

if STYLE == 'wild':
    ch = R4.Channel(style='wild')
else:
    cfg = dict(R4.STYLES[STYLE])
    cfg.update({k: (tuple(v) if isinstance(v, list) else v) for k, v in OV.items()})
    R4.STYLES['_tune'] = cfg
    for k, v in OVA.items():
        R4.AIRCRAFT[k]['snr'] = tuple(v)
    ch = R4.Channel(style='_tune')
    ch.style = STYLE
clean = sorted(glob.glob(os.path.join(P.iter_dir('v4.8'), 'clean', '*.wav')) + glob.glob(os.path.join(P.iter_dir('v5.0'), 'clean', '*fr*.wav')))
if not clean:
    clean = sorted(glob.glob(os.path.join(P.iter_dir('enbank'), 'clean', '*.wav')))
if not clean:
    raise FileNotFoundError(f'No clean reference WAVs found in {P.ITER_DIR} (expected v4.8/clean or enbank/clean)')
syn = []
for k, fp in enumerate(clean):
    y, _ = sf.read(fp, dtype='float32')
    role = 'pilot' if '_pilot' in os.path.basename(fp) else 'atco'
    for s in range(2):
        z, _ = ch(y, np.random.default_rng([k, s, 77]), role=role)
        syn.append(stats(z.astype(np.float64)))


def pr(rows, key):
    v = [r[key] for r in rows if key in r]
    if not v:
        return '   n/a    n/a    n/a'
    return ' '.join(f'{np.percentile(v, q):6.2f}' for q in (10, 50, 90))


print(f'{STYLE} {json.dumps(OV)} {json.dumps(OVA)}')
for key in ('noise', 'lf', 'sig', 'bak', 'ovrl'):
    print(f'  {key:5s} real {pr(real, key)} | synth {pr(syn, key)}')
