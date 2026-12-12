"""Screen every speaker of every voice model on one ATC sentence: intelligibility (ASR word error rate),
natural speaking rate and DNSMOS signal quality. Output: speakers.json (used by gen4 to keep only good speakers
and to set each speaker's own rate).  Resumable."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../tsa")))
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import os, sys, json, time, random, re, unicodedata
import numpy as np
import paths as P
import torch
torch.set_num_threads(2)
import gen4 as G, voices as V, gen as G3

OUT = P.SPEAKERS_FILE
SENT = {'en': [('en', 'lufthansa four two seven charlie, climb flight level two four zero, turn left heading three one zero, '
                      'contact geneva radar one two seven decimal two five, good day.')],
        'fr': [('fr', 'air france quatre deux sept charlie, montez au niveau deux quatre zéro, tournez à gauche cap trois un zéro, '
                      'contactez genève radar un deux sept décimale deux cinq, au revoir.')]}
REF = {k: v[0][1].replace(',', '').replace('.', '') for k, v in SENT.items()}

pool = G.Voices4(P.MODELS_DIR)
models = [k for k, _ in pool.native_en]
if 'vits-piper-en_US-l2arctic-medium' in pool.v:
    models.append('vits-piper-en_US-l2arctic-medium')
models += [k for k, _ in pool.fr]
res = P.read_json(OUT) if os.path.exists(OUT) else {}

from transformers import Wav2Vec2Processor, AutoModelForCTC
ASR = {'en': 'Jzuluaga/wav2vec2-large-960h-lv60-self-en-atc-uwb-atcc-and-atcosim', 'fr': 'bofenghuang/asr-wav2vec2-ctc-french'}
asr = {l: (Wav2Vec2Processor.from_pretrained(m), AutoModelForCTC.from_pretrained(m).eval()) for l, m in ASR.items()}
from speechmos import dnsmos
FR_NUM = {'0': 'zéro', '1': 'un', '2': 'deux', '3': 'trois', '4': 'quatre', '5': 'cinq', '6': 'six', '7': 'sept', '8': 'huit', '9': 'neuf'}


def norm(s, lang):
    s = s.lower().replace("'", ' ').replace('-', ' ').replace('œ', 'oe').replace('æ', 'ae')
    if lang == 'fr':
        s = re.sub(r'\d', lambda m: ' ' + FR_NUM[m.group(0)] + ' ', s)
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z ]', ' ', s).split()


def wer(r, h):
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(len(r), 1)


T0 = time.time()
import soxr
for k in models:
    vo = pool.v[k]
    lang = 'fr' if vo.l1 == 'fr' else 'en'
    ids, nph = G.ids_for(vo, G.ipa_parts(vo, V.tts_normalize(SENT[lang]), None, 0, random.Random(0)))
    ns0, ls0, nw0 = pool.defaults[k]
    done = res.setdefault(k, {})
    sids = list(range(vo.n_spk))
    if len(sids) > 200:   # big LibriTTS-R model: a fixed random subset is plenty
        sids = sorted(random.Random(7).sample(sids, min(300, len(sids))))
    for sid in sids:
        if str(sid) in done:
            continue
        if vo.n_spk > 200 and len(done) >= 225:   # enough LibriTTS-R speakers
            break
        pool.base.touch(vo)
        y = G3.trim(vo.synth(ids, sid=sid, noise_scale=ns0, length_scale=ls0, noise_w=nw0), vo.sr)
        y16 = soxr.resample(y, vo.sr, 16000).astype(np.float32)
        x = y16 / (np.abs(y16).max() + 1e-9) * 0.9
        proc, mod = asr[lang]
        with torch.no_grad():
            hyp = proc.batch_decode(mod(proc(x, sampling_rate=16000, return_tensors='pt').input_values).logits.argmax(-1))[0]
        xm = np.clip(x * 0.5, -1, 1)
        if len(xm) < 16000:
            xm = np.pad(xm, (0, 16000 - len(xm)))
        q = dnsmos.run(xm, sr=16000)
        done[str(sid)] = dict(wer=round(wer(norm(REF[lang], lang), norm(hyp, lang)), 3), spp=round(len(y) / vo.sr / max(nph, 1), 4),
                              sig=round(float(q['sig_mos']), 2), ovrl=round(float(q['ovrl_mos']), 2), hyp=hyp)
        if len(done) % 25 == 0:
            P.write_json(OUT, res)
            print('@@', k, sid + 1, '/', vo.n_spk, round(time.time() - T0), flush=True)
    P.write_json(OUT, res)
    w = [v['wer'] for v in done.values()]
    print('@@MODEL', k, vo.n_spk, 'median wer', round(float(np.median(w)), 3), 'ok<=0.15', sum(x <= 0.15 for x in w), round(time.time() - T0), flush=True)
print('@@DONE', round((time.time() - T0) / 60, 1))
