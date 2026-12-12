"""Long-term speech spectrum (loud frames, 200 Hz bands, re the 300-2600 Hz level): real clips vs synthetic EN or FR
through radio4, for one style. A brighter synthetic spectrum (more 1.3-2.7 kHz) is easier to understand than the real one.

Usage:
  ltas_check.py STYLE ['{"param": value}'] [--lang en|fr] [--bank-dir DIR] [--fr-shelf-db -2.5]
"""
import argparse
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../tsa")))
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import os, sys, io, json
import numpy as np, soundfile as sf, pandas as pd, soxr
import paths as P
import radio4 as R4, metrics4 as M

BANDS = list(range(100, 3900, 200))


def ltas(x):
    Pw = M.stft_pow(x)
    sp = M.band_db(Pw, 300, 2600)
    lo, hi = np.percentile(sp, 10), np.percentile(sp, 95)
    loud = sp > lo + 0.75 * (hi - lo)
    if not loud.any():
        return None
    ref = np.median(M.band_db(Pw[loud], 300, 2600))
    return [np.median(M.band_db(Pw[loud], f, f + 200)) - ref for f in BANDS]


def main(argv=None):
    ap = argparse.ArgumentParser(description='Compare real vs synthetic LTAS through radio4.')
    ap.add_argument('style', choices=['atco2', 'uwb', 'wild'])
    ap.add_argument('overrides', nargs='?', default='', help='Optional JSON dict of radio4 style overrides')
    ap.add_argument('--lang', choices=['en', 'fr'], default='en', help='Calibration bank language (enbank or frbank)')
    ap.add_argument('--bank-dir', default=None, help='Override clean bank directory')
    ap.add_argument('--fr-shelf-db', type=float, default=-2.5, help='Pre-radio 2 kHz high-shelf EQ (dB) applied when --lang fr')
    args = ap.parse_args(argv)

    STYLE = args.style
    OV = json.loads(args.overrides) if args.overrides else {}

    real = []
    if STYLE in ('atco2', 'uwb'):
        f = P.eval_parquet(STYLE)
        df = pd.read_parquet(f)
        for _, a in df.sample(min(150, len(df)), random_state=5).iterrows():
            y, sr = sf.read(io.BytesIO(a['audio']['bytes']), dtype='float64')
            if y.ndim > 1:
                y = y.mean(1)
            v = ltas(soxr.resample(y, sr, 16000, quality='VHQ') if sr != 16000 else y)
            if v is not None:
                real.append(v)

    if STYLE == 'wild':
        ch = R4.Channel(style='wild')
    else:
        cfg = dict(R4.STYLES[STYLE])
        cfg.update({k: (tuple(map(tuple, v)) if (isinstance(v, list) and v and isinstance(v[0], list)) else (tuple(v) if isinstance(v, list) else v))
                    for k, v in OV.items()})
        R4.STYLES['_d'] = cfg
        ch = R4.Channel(style='_d')
        ch.style = STYLE

    bank_dir = args.bank_dir or P.iter_dir('frbank' if args.lang == 'fr' else 'enbank')
    bank = P.read_json(os.path.join(bank_dir, 'meta.json'))
    syn = []
    for k, m in enumerate(bank):
        y, _ = sf.read(os.path.join(bank_dir, 'clean', f"{m['name']}.wav"), dtype='float32')
        if args.lang == 'fr' and args.fr_shelf_db != 0.0:
            y = R4._shelf(y, 2000, args.fr_shelf_db, True).astype(np.float32)
        z, _ = ch(y, np.random.default_rng([k, 0, 4242]), role=m['role'])
        v = ltas(z.astype(np.float64))
        if v is not None:
            syn.append(v)

    s = np.nanmedian(syn, 0)
    print(STYLE, f'lang={args.lang}', json.dumps(OV))
    print('Hz     ' + ' '.join(f'{b:5d}' for b in BANDS))
    if real:
        r = np.nanmedian(real, 0)
        print('real   ' + ' '.join(f'{v:5.1f}' for v in r))
        print('synth  ' + ' '.join(f'{v:5.1f}' for v in s))
        print('r - s  ' + ' '.join(f'{a - b:5.1f}' for a, b in zip(r, s)))
        print('mean |r-s| 300-3700:', round(float(np.mean(np.abs((r - s)[1:]))), 2))
    else:
        print('synth  ' + ' '.join(f'{v:5.1f}' for v in s))


if __name__ == '__main__':
    main()
