"""Bank of English clean voices made with the approved v4.8 voice pipeline (gen4 + atc_text + ASR gate), used to
calibrate the radio channel against real recordings. Only the voice before the radio is kept.
usage: gen_en_bank.py OUT_DIR N"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../tsa")))
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import os, sys, json, re, unicodedata
import numpy as np, soundfile as sf
import paths as P
import torch
torch.set_num_threads(2)
import gen4 as G, metrics4 as M, atc_text as T
from transformers import Wav2Vec2Processor, AutoModelForCTC

OUT, N = sys.argv[1], int(sys.argv[2])
os.makedirs(os.path.join(OUT, 'clean'), exist_ok=True)
S = G.Synth4(P.MODELS_DIR)
EN_ID = os.environ.get('TSA_EN_GATE_ASR', 'Jzuluaga/wav2vec2-large-960h-lv60-self-en-atc-atcosim')
proc, mod = Wav2Vec2Processor.from_pretrained(EN_ID), AutoModelForCTC.from_pretrained(EN_ID).eval()


def transcribe(x):
    x = np.asarray(x, np.float32); x = x / (np.abs(x).max() + 1e-9) * 0.9
    x = np.concatenate([np.zeros(4800, np.float32), x, np.zeros(3200, np.float32)])
    with torch.no_grad():
        return proc.batch_decode(mod(proc(x, sampling_rate=16000, return_tensors='pt').input_values).logits.argmax(-1))[0]


metas, seed, k = [], 700000, 0
roles = {'atco': 0, 'pilot': 0}
while len(metas) < N and seed < 700000 + 20 * N:
    _, _, m0 = T.sample(T.Gen(f'text-{seed}'))
    if m0['lang'] != 'en' or roles[m0['role']] >= N / 2:
        seed += 1
        continue
    got = None
    for att in range(4):
        try:
            z, m, y = S.sample(k, seed, style='atco2', want_clean=True, vseed=seed + att * 10_000_000)
        except Exception:
            continue
        ref = M.norm_words(m['text'], 'en')
        e, n = M.wer_counts(ref, M.norm_words(transcribe(y), 'en'))
        if len(ref) >= 4 and e / n > 0.3:
            continue
        got = (m, y)
        break
    seed += 1
    if got is None:
        continue
    m, y = got
    k += 1
    roles[m['role']] += 1
    name = f"{k:03d}_{m['role']}"
    sf.write(f'{OUT}/clean/{name}.wav', y, 16000, subtype='PCM_16')
    metas.append(dict(name=name, text=m['text'], role=m['role'], voice=m['tts']['voice'], speaker=m['tts']['speaker'],
                      label=m['tts'].get('voice_label')))
    if k % 20 == 0:
        print('@@', k, flush=True)
P.write_json(f'{OUT}/meta.json', metas, indent=1, ensure_ascii=False)
print('@@DONE', len(metas), roles)
