"""Run audit_audio over real clips (ATCO2, UWB test), synthetic English (v4.8), French v4.8 (Piper),
French v5.0 (Chatterbox: raw output and after tempo), and the VoxPopuli reference voices.
usage: run_audit.py OUT.json [extra_tag ...]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../tsa")))
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import sys, io, json, glob, os, re, random
import numpy as np, soundfile as sf, pyarrow.parquet as pq
import paths as P
import audit_audio as A

OUT = sys.argv[1]
EXTRA = sys.argv[2:]
groups = {}


def run(name, items, lang, clean):
    texts = [t for _, t, _ in items]
    ipas = A.phonemes(texts, lang)
    rows = []
    for (src, text, sr), ipa in zip(items, ipas):
        try:
            y = A.load(src, sr)
            r = A.audit_one(y, text, lang, clean, ipa=ipa)
        except Exception as e:
            print('ERR', name, e); r = None
        if r is not None:
            r['src'] = src if isinstance(src, str) else ''
            r['text'] = text
        rows.append(r)
    groups[name] = rows
    print(name, json.dumps(A.summarize(rows)), flush=True)


def clean_txt(t):
    t = re.sub(r'\[[^\]]*\]|<[^>]*>', ' ', t)
    return ' '.join(t.split())


def parquet_items(path, n=None, seed=0):
    t = pq.read_table(path).to_pylist()
    random.Random(seed).shuffle(t)
    out = []
    for r in t[:n] if n else t:
        a = r['audio']
        y, sr = sf.read(io.BytesIO(a['bytes']), dtype='float32')
        txt = clean_txt(r['text'])
        if len(txt.split()) >= 3:
            out.append((y, txt, sr))
    return out


run('real_uwb', parquet_items(P.eval_parquet('uwb'), 500), 'en', False)
run('real_atco2', parquet_items(P.eval_parquet('atco2')), 'en', False)


def synth_items(tag, lang, use_tts_text=True):
    d = P.iter_dir(tag)
    meta = P.read_json(os.path.join(d, 'meta.json'))
    rep = P.read_json(os.path.join(d, 'report.json'))
    out = []
    for r, m in zip(rep['samples'], meta):
        if m['lang'] != lang:
            continue
        txt = (m.get('tts') or {}).get('tts_text') if use_tts_text else None
        out.append((os.path.join(d, 'clean', f"{r['name']}.wav"), txt or m['text'], 16000))
    return out


run('en_v4.8_clean', synth_items('v4.8', 'en'), 'en', True)
run('fr_v4.8_clean', synth_items('v4.8', 'fr'), 'fr', True)
run('fr_v5.0_clean', synth_items('v5.0', 'fr'), 'fr', True)
d_v50 = P.iter_dir('v5.0')
items = P.read_json(os.path.join(d_v50, 'items.json'))
run('fr_v5.0_raw', [(os.path.join(d_v50, 'cb', f"{it['id']}.wav"), it['tts'], 24000) for it in items], 'fr', True)
import csv
with open(os.path.join(P.VOX_REFS_DIR, 'refs.csv'), encoding='utf-8') as _f:
    refs = list(csv.DictReader(_f))
run('vox_refs', [(os.path.join(P.VOX_REFS_DIR, r['file']), r['text'], 16000) for r in refs], 'fr', True)
for tag in EXTRA:
    run(f'fr_{tag}_clean', synth_items(tag, 'fr'), 'fr', True)
P.write_json(OUT, {k: v for k, v in groups.items()}, default=float)
