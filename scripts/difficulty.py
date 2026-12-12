"""How hard is a message to understand? Real ATCO2 / UWB-ATCC clips vs synthetic English sent through radio4.

Two judges, neither of them trained on ATCO2 or UWB:
  - a neutral listener: wav2vec2 fine-tuned on ATCOSIM only (knows ATC words and accents, never heard these radios),
    scored as word error rate per clip;
  - DNSMOS P.835 (speech distortion SIG, background BAK, overall OVRL).
The target is the same distribution as the real clips, style by style, including the hardest 10-25 %.

usage: difficulty.py STYLE ['{"param": value, ...}'] [draws]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../tsa")))
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import os, sys, io, re, json, glob
import numpy as np, soundfile as sf, pandas as pd, soxr
os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
import paths as P
import torch
torch.set_num_threads(2)
import radio4 as R4, metrics4 as M
from speechmos import dnsmos
from transformers import Wav2Vec2Processor, AutoModelForCTC

STYLE = sys.argv[1]
OV = json.loads(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else {}
DRAWS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
LID = 'Jzuluaga/wav2vec2-large-960h-lv60-self-en-atc-atcosim'
proc, mod = Wav2Vec2Processor.from_pretrained(LID), AutoModelForCTC.from_pretrained(LID).eval()


def listen(x):
    x = np.asarray(x, np.float32); x = x / (np.abs(x).max() + 1e-9) * 0.9
    x = np.concatenate([np.zeros(4800, np.float32), x, np.zeros(3200, np.float32)])
    with torch.no_grad():
        return proc.batch_decode(mod(proc(x, sampling_rate=16000, return_tensors='pt').input_values).logits.argmax(-1))[0].lower()


def judge(x, text):
    ref = M.norm_words(text, 'en')
    e, n = M.wer_counts(ref, M.norm_words(listen(x), 'en'))
    xm = np.clip(x * 0.5 / (np.abs(x).max() + 1e-9), -1, 1).astype(np.float32)
    if len(xm) < 16000:
        xm = np.pad(xm, (0, 16000 - len(xm)))
    q = dnsmos.run(xm, sr=16000)
    return dict(e=int(e), n=int(n), wer=e / max(1, n), sig=float(q['sig_mos']), bak=float(q['bak_mos']), ovrl=float(q['ovrl_mos']))


def clean_txt(t):
    return ' '.join(re.sub(r'\[[^\]]*\]|<[^>]*>', ' ', t).split())


os.makedirs(P.ITER_DIR, exist_ok=True)
real = []
if STYLE in ('atco2', 'uwb'):
    cache = os.path.join(P.ITER_DIR, f'diff_real_{STYLE}.json')
    if os.path.exists(cache):
        real = P.read_json(cache)
    else:
        f = P.eval_parquet(STYLE)
        df = pd.read_parquet(f)
        d = df.sample(min(300, len(df)), random_state=5)
        for _, a in d.iterrows():
            txt = clean_txt(a['text'])
            if len(txt.split()) < 3:
                continue
            y, sr = sf.read(io.BytesIO(a['audio']['bytes']), dtype='float32')
            if y.ndim > 1:
                y = y.mean(1)
            if sr != 16000:
                y = soxr.resample(y, sr, 16000, quality='VHQ').astype(np.float32)
            real.append(judge(y, txt))
        P.write_json(cache, real)

if STYLE == 'wild':
    ch = R4.Channel(style='wild')
else:
    cfg = dict(R4.STYLES[STYLE])
    cfg.update({k: (tuple(v) if isinstance(v, list) else v) for k, v in OV.items() if not k.startswith('_')})
    R4.STYLES['_d'] = cfg
    for k, v in OV.items():                       # '_jet': [lo, hi] -> aircraft noise SNR
        if k.startswith('_') and k[1:] in R4.AIRCRAFT:
            R4.AIRCRAFT[k[1:]]['snr'] = tuple(v)
    ch = R4.Channel(style='_d')
    ch.style = STYLE
enbank = P.iter_dir('enbank')
bank = P.read_json(os.path.join(enbank, 'meta.json'))
syn = []
for k, m in enumerate(bank):
    y, _ = sf.read(os.path.join(enbank, 'clean', f"{m['name']}.wav"), dtype='float32')
    for s in range(DRAWS):
        z, info = ch(y, np.random.default_rng([k, s, 4242]), role=m['role'])
        r = judge(z.astype(np.float32), m['text'])
        r['bad'] = bool(info.get('bad'))
        syn.append(r)


def show(rows, name):
    w = np.array([r['wer'] for r in rows])
    corpus = sum(r['e'] for r in rows) / sum(r['n'] for r in rows)
    out = dict(corpus_wer=round(100 * corpus, 1), wer_p25_50_75_90=[round(float(np.percentile(w, q)), 2) for q in (25, 50, 75, 90)],
               very_hard=round(float(np.mean(w >= 0.8)), 2))
    for k in ('sig', 'bak', 'ovrl'):
        out[k] = [round(float(np.percentile([r[k] for r in rows], q)), 2) for q in (10, 50, 90)]
    print(f'  {name:6s} n={len(rows):3d} ' + json.dumps(out), flush=True)
    return out


print(STYLE, json.dumps(OV), 'draws', DRAWS)
res = dict(synth=show(syn, 'synth'))
if real:
    res['real'] = show(real, 'real')
P.write_json(os.path.join(P.ITER_DIR, f'diff_{STYLE}_last.json'), dict(ov=OV, **res))
