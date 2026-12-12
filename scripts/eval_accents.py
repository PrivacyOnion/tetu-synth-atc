"""How much does each accent rule set hurt intelligibility? Same sentences and voices, rules at a fixed strength,
ASR word error rate compared with the same voices without rules. Output: accents_eval.json"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../tsa")))
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import os, sys, json, random, re, unicodedata, time
import numpy as np, soxr
import paths as P
import torch
torch.set_num_threads(2)
import gen4 as G, voices as V, gen as G3, atc_text as T
from transformers import Wav2Vec2Processor, AutoModelForCTC

STRENGTH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
pool = G.Voices4(P.MODELS_DIR)
ASR = {'en': 'Jzuluaga/wav2vec2-large-960h-lv60-self-en-atc-uwb-atcc-and-atcosim', 'fr': 'bofenghuang/asr-wav2vec2-ctc-french'}
asr = {l: (Wav2Vec2Processor.from_pretrained(m), AutoModelForCTC.from_pretrained(m).eval()) for l, m in ASR.items()}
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
    return d[len(h)], max(len(r), 1)


def sentences(lang, n):
    out, s = [], 123000
    while len(out) < n:
        text, segs, meta = T.sample(T.Gen(f'text-{s}'))
        s += 1
        if meta['lang'] == lang and not meta.get('code_switch') and len(text.split()) >= 6:
            out.append((text, segs))
    return out


def run(vo, sid, segs, text, lang, acc, strength):
    parts = G.ipa_parts(vo, V.tts_normalize(segs), acc, strength, random.Random(1))
    ids, _ = G.ids_for(vo, parts)
    ns0, ls0, nw0 = pool.defaults[vo.name]
    y = G3.trim(vo.synth(ids, sid=sid, noise_scale=ns0, length_scale=ls0, noise_w=nw0), vo.sr)
    x = soxr.resample(y, vo.sr, 16000).astype(np.float32)
    x = x / (np.abs(x).max() + 1e-9) * 0.9
    proc, mod = asr[lang]
    with torch.no_grad():
        hyp = proc.batch_decode(mod(proc(x, sampling_rate=16000, return_tensors='pt').input_values).logits.argmax(-1))[0]
    return wer(norm(text, lang), norm(hyp, lang)), hyp


T0 = time.time()
res = {}
for lang, voices, rulesets in (('en', [('vits-piper-en_GB-vctk-medium', 4), ('vits-piper-en_US-ryan-medium', 0)], list(V.ACCENTS_EN)),
                               ('fr', [('vits-piper-fr_FR-siwis-medium', 0), ('vits-piper-fr_FR-upmc-medium', 1)], list(V.ACCENTS_FR))):
    sents = sentences(lang, 6)
    for acc in [None] + rulesets:
        e = n = 0
        ex = None
        for k, sid in voices:
            vo = pool.v[k]
            pool.base.touch(vo)
            for text, segs in sents:
                (ee, nn), hyp = run(vo, sid, segs, text, lang, acc, STRENGTH if acc else 0.0)
                e += ee; n += nn
                if ex is None and acc:
                    ex = (text, hyp)
        res[f'{lang}:{acc or "none"}'] = dict(wer=round(e / n, 3), example=ex)
        print(f'{lang}:{acc or "none":<6} wer {e / n:.3f}', '|', (ex[1][:70] if ex else ''), round(time.time() - T0), flush=True)
os.makedirs(P.EVAL_OUT_DIR, exist_ok=True)
P.write_json(os.path.join(P.EVAL_OUT_DIR, f'accents_eval_{STRENGTH}.json'), res, indent=1, ensure_ascii=False)
