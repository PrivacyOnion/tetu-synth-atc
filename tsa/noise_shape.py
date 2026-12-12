"""Noise and speech spectra of real vs synthetic clips, band by band, relative to the 300-2600 Hz speech level.
usage: noise_shape.py TAG"""
import os, sys, io, json, glob
try:
    from . import paths as P
    from . import metrics4 as M
except ImportError:
    import paths as P
    import metrics4 as M
import numpy as np, pandas as pd, soundfile as sf
from scipy.signal import resample_poly
def dec(a):
    x, sr = sf.read(io.BytesIO(a['bytes']), dtype='float64')
    if x.ndim > 1: x = x.mean(1)
    if sr != 16000: x = resample_poly(x, 16000, sr)
    return x
edges = [0, 150, 300, 500, 800, 1200, 1800, 2500, 3000, 3500, 4000, 5000, 6000, 7000, 8000]
def shape(x):
    P = M.stft_pow(x)
    sp = M.band_db(P, 300, 2600)
    lo, hi = np.percentile(sp, 10), np.percentile(sp, 95)
    act = sp > lo + 0.55 * (hi - lo); idx = np.where(act)[0]
    if len(idx) < 5: return None
    inside = np.zeros(len(sp), bool); inside[idx[0]:idx[-1] + 1] = True
    pause = inside & (sp < lo + 0.25 * (hi - lo))
    loud = act & (sp > lo + 0.75 * (hi - lo))
    if pause.sum() < 4 or loud.sum() < 4: return None
    ref = np.median(M.band_db(P[loud], 300, 2600))
    nz = [np.median(M.band_db(P[pause], a, b)) - ref for a, b in zip(edges[:-1], edges[1:])]
    spk = [np.median(M.band_db(P[loud], a, b)) - ref for a, b in zip(edges[:-1], edges[1:])]
    return nz, spk
if __name__ == '__main__':
    out = {}
    for name, f in [('atco2', P.eval_parquet('atco2')), ('uwb', P.eval_parquet('uwb'))]:
        df = pd.read_parquet(f)
        d = df.sample(min(150, len(df)), random_state=2)
        r = [shape(dec(a['audio'])) for _, a in d.iterrows()]
        r = [x for x in r if x]
        out['real_' + name] = (np.median([x[0] for x in r], 0), np.median([x[1] for x in r], 0))
    tag = sys.argv[1]
    tag_dir = P.iter_dir(tag)
    m = P.read_json(os.path.join(tag_dir, 'meta.json'))
    rp = P.read_json(os.path.join(tag_dir, 'report.json'))['samples']
    for st in ('atco2', 'uwb'):
        r = []
        for mm, ss in zip(m, rp):
            if mm['style'] == st:
                x, sr = sf.read(os.path.join(tag_dir, f"{ss['name']}.wav"), dtype='float64')
                if x.ndim > 1:
                    x = x.mean(1)
                if sr != 16000:
                    x = resample_poly(x, 16000, sr)
                s = shape(x)
                if s: r.append(s)
        if r:
            out['syn_' + st] = (np.median([x[0] for x in r], 0), np.median([x[1] for x in r], 0))
    print('band(Hz)      ' + ' '.join(f'{a // 100:>4}' for a in edges[:-1]))
    for st in ('atco2', 'uwb'):
        for kind, i in (('noise', 0), ('speech', 1)):
            print(f'{st:5} {kind:6} real ' + ' '.join(f'{v:4.0f}' for v in out['real_' + st][i]))
            if 'syn_' + st in out:
                print(f'{st:5} {kind:6} syn  ' + ' '.join(f'{v:4.0f}' for v in out['syn_' + st][i]))
