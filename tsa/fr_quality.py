"""French intelligibility checks shared by the v5.x scripts.

asr(x16k)            -> transcript from bofenghuang/asr-wav2vec2-ctc-french (offline cache)
per(ref_tts, hyp)    -> phoneme error rate: both sides phonemized with espeak fr-fr, Levenshtein on phones.
                        Works on what the voice was asked to say (the respelled TTS text), so a French
                        ASR that writes 'wiski' for 'whiskey' or 'hôtel' for 'hotel' is not counted wrong.
wer(ref_text, hyp)   -> word error rate with French homophones folded (metrics4.norm_words)
mos(x16k)            -> DNSMOS P.835 (sig, bak, ovrl)
"""
import os, re, unicodedata
import numpy as np
try:
    from . import metrics4 as M
except ImportError:
    import metrics4 as M

_ASR = {}


def _load_asr():
    import torch
    if not _ASR:
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
        dev = os.environ.get('TSA_ASR_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
        if dev == 'cpu':
            torch.set_num_threads(2)
        from transformers import Wav2Vec2Processor, AutoModelForCTC
        FR_ID = os.environ.get('TSA_FR_ASR', 'bofenghuang/asr-wav2vec2-ctc-french')
        _ASR['p'] = Wav2Vec2Processor.from_pretrained(FR_ID)
        _ASR['m'] = AutoModelForCTC.from_pretrained(FR_ID).to(dev).eval()
        _ASR['dev'] = dev
    return _ASR['p'], _ASR['m'], _ASR['dev']


def _prep_wav(x):
    x = np.asarray(x, np.float32)
    x = x / (np.abs(x).max() + 1e-9) * 0.9
    return np.concatenate([np.zeros(4800, np.float32), x, np.zeros(3200, np.float32)])


def asr_batch(wavs, batch_size=16):
    """Transcribe a list of 16 kHz mono float waveforms in GPU/CPU batches."""
    if not wavs:
        return []
    import torch
    proc, mod, dev = _load_asr()
    out = []
    step = max(1, int(batch_size))
    with torch.inference_mode():
        for i in range(0, len(wavs), step):
            chunk = [_prep_wav(w) for w in wavs[i:i + step]]
            if len(chunk) == 1:
                inp = proc(chunk[0], sampling_rate=16000, return_tensors='pt')
            else:
                inp = proc(chunk, sampling_rate=16000, return_tensors='pt', padding=True)
            kw = {k: v.to(dev) for k, v in inp.items() if k in ('input_values', 'attention_mask')}
            lg = mod(**kw).logits
            out.extend(proc.batch_decode(lg.argmax(-1).cpu()))
    return out


def asr(x):
    return asr_batch([x], batch_size=1)[0]


def _plain(s):
    s = s.lower().replace('-', ' ').replace("'", ' ').replace('’', ' ')
    s = re.sub(r"[^\w\s]", ' ', s)
    return ' '.join(s.split())


def _phones(texts):
    try:
        from . import audit_audio as A
    except ImportError:
        import audit_audio as A
    ipa = A.phonemes([_plain(t) or 'a' for t in texts], 'fr')
    out = []
    for s in ipa:
        s = unicodedata.normalize('NFC', s.replace(' ', '').replace('ː', ''))
        toks, i = [], 0
        while i < len(s):                         # keep a nasal tilde with its vowel
            if i + 1 < len(s) and s[i + 1] == '̃':
                toks.append(s[i:i + 2]); i += 2
            else:
                toks.append(s[i]); i += 1
        out.append(toks)
    return out


def lev(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[len(b)]


def per(ref_tts, hyp):
    ref_p, hyp_p = _plain(ref_tts), _plain(hyp)
    if not ref_p:
        return 0.0 if not hyp_p else 1.0
    if not hyp_p:
        return 1.0
    r, h = _phones([ref_p, hyp_p])
    return lev(r, h) / max(1, len(r))


# spellings the French ASR uses for radio words (not pronunciation errors): folded before scoring
ALIAS = {'juliette': 'juliett', 'juliet': 'juliett', 'alpha': 'alfa', 'charli': 'charlie', 'whisky': 'whiskey', 'wisky': 'whiskey',
         'novembre': 'november', 'oskar': 'oscar', 'zoulou': 'zulu', 'roméo': 'romeo', 'québec': 'quebec', 'hôtel': 'hotel',
         'corsaire': 'corsair', 'baltique': 'baltic', 'transponder': 'transpondeur'}


def _alias(s):
    return ' '.join(ALIAS.get(w, w) for w in s.lower().replace('-', ' ').split())


def wer(ref_text, hyp):
    e, n = M.wer_counts(M.norm_words(_alias(ref_text), 'fr'), M.norm_words(_alias(hyp), 'fr'))
    return e / max(1, n), e, n


def mos(x):
    from speechmos import dnsmos
    x = np.clip(np.asarray(x, np.float32), -1, 1)
    x = x * 0.5 / (np.abs(x).max() + 1e-9)
    if len(x) < 16000:
        x = np.pad(x, (0, 16000 - len(x)))
    q = dnsmos.run(x, sr=16000)
    return {k: float(q[k]) for k in ('sig_mos', 'bak_mos', 'ovrl_mos')}
