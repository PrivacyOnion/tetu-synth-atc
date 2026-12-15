"""TSA v2 voice engine: OmniVoice zero-shot TTS (k2-fsa/OmniVoice, Apache-2.0) driven by TSA phraseology.

Why: Piper/VITS gives ~400 read-speech voices with rule-based accents. OmniVoice gives (a) voice DESIGN from
attributes incl. 10 English accents (australian, british, indian, russian, ...) and (b) cross-lingual voice CLONING
from short L1 prompts (VoxPopuli CC0: cs, sk, de, fr, ...), which carries the speaker's L1 accent into English -
real Czech / Slovak / Swiss-German / French accented controllers and pilots, thousands of distinct voices.

Voice per utterance follows TSA's own accent sampler (tsa.gen.choose_accent: airport ATCO mix, airline home):
  L1 with a prompt pool      -> clone a random speaker of that L1 (cross-lingual accent)
  hi / zh / ko / ja / pt / ru -> design '<x> accent'
  native                      -> design american / british / australian (YSSY) / canadian
Only CLEAN audio is written (+ manifest rows with always_fly=true): the trainer renders a fresh tsa.radio4 VHF
channel on every epoch. With --qc-model every utterance is re-recognised and its WER stored as qc_wer (training drops qc_wer > QC_MAX_WER).

usage:  python asr/omni_synth.py --out synth/omni --num 20000 --prompts prompts
"""
import argparse
import json
import os
import random
import re
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _d in (_ROOT, os.path.join(_ROOT, 'tsa')):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import soundfile as sf
import soxr

LANG_TAG = {'en': 'en-US', 'fr': 'fr-FR'}
DESIGN_ACC = {'hi': 'indian', 'l2:hi': 'indian', 'zh': 'chinese', 'l2:zh': 'chinese', 'ko': 'korean', 'l2:ko': 'korean',
              'ja': 'japanese', 'pt': 'portuguese', 'ru': 'russian', 'uk': 'russian', 'be': 'russian', 'l2:ar': None}
CLONE_ALIAS = {'cs': 'cs', 'sk': 'sk', 'pl': 'pl', 'hu': 'hu', 'ro': 'ro', 'de': 'de', 'nl': 'nl', 'fr': 'fr', 'it': 'it',
               'es': 'es', 'l2:es': 'es', 'fi': 'fi', 'hr': 'hr', 'sl': 'sl', 'lt': 'lt', 'et': 'et',
               'sv': 'en_accented', 'da': 'en_accented', 'el': 'en_accented', 'tr': 'en_accented',
               'ar': 'en_accented', 'l2:ar': 'en_accented', 'vi': 'en_accented'}
ACRO = {'klm', 'csa', 'ils', 'vor', 'ndb', 'rnp', 'tma', 'ctr', 'dme', 'gps', 'ifr', 'vfr', 'atc', 'sid', 'rvr', 'qnh',
        'qfe', 'tcas', 'fms', 'eta', 'etd', 'lpv', 'ga'}
WORDY = {'atis': 'atis', 'awos': 'awos'}
# local place names inside English, pronounced the local way (OmniVoice accepts inline CMU/ARPAbet overrides)
PHON = {'praha': '[P R AA1 HH AH0]', 'ruzyně': '[R UW1 Z IH0 N Y EH0]', 'ruzyne': '[R UW1 Z IH0 N Y EH0]',
        'štefánik': '[SH T EH1 F AA0 N IH0 K]', 'stefanik': '[SH T EH1 F AA0 N IH0 K]', 'brno': '[B ER1 N AO0]'}


def tts_text(segs, lang):
    """TSA segments -> one TTS string: acronyms / spelled letters upper-cased so the TTS spells them."""
    parts = []
    for seg in segs:
        sl, t = seg[0], seg[1]
        t = re.sub(r'\b([a-z])(?: ([a-z]))+\b', lambda m: m.group(0).upper(), t)   # 'q n h' -> 'Q N H'
        t = ' '.join(PHON.get(w.strip(','), w) if w.strip(',') in PHON else (' '.join(w.upper()) if w in ACRO else w)
                     for w in t.split(' '))
        parts.append(t)
    s = ' '.join(parts).strip().strip(',')
    return (s[:1].upper() + s[1:] + '.') if s else s


def pick_voice(acc, meta, rng, pools):
    """-> (mode, payload, label). mode 'clone' payload = prompt dict; 'design' payload = instruct string."""
    key = acc[3:] if isinstance(acc, str) and acc.startswith('l2:') and acc not in DESIGN_ACC else acc
    gender = 'male' if rng.random() < 0.72 else 'female'
    age = rng.choice(['young adult', 'middle-aged', 'middle-aged', 'young adult', 'elderly'])
    pitch = rng.choice(['low pitch', 'moderate pitch', 'moderate pitch', 'high pitch'] if gender == 'male'
                       else ['moderate pitch', 'high pitch', 'moderate pitch', 'low pitch'])
    pool_key = CLONE_ALIAS.get(acc) or CLONE_ALIAS.get(key)
    if pool_key and pools.get(pool_key) and rng.random() < 0.9:
        p = rng.choice(pools[pool_key])
        return 'clone', p, f'clone:{pool_key}:{p["speaker"]}'
    if acc in DESIGN_ACC or key in DESIGN_ACC:
        a = DESIGN_ACC.get(acc, DESIGN_ACC.get(key))
    elif acc in ('native', 'en') or key in ('native', 'en'):
        sc = meta.get('scenario', '')
        if sc.startswith('Y'):
            a = 'australian' if rng.random() < 0.85 else rng.choice(['british', 'american'])
        elif sc[:2] in ('EG', 'EI'):
            a = 'british' if rng.random() < 0.8 else 'american'
        else:
            a = rng.choice(['american', 'british', 'american', 'british', 'canadian', 'australian'])
    else:   # L1 without a clone pool yet: neutral design voice (a wrong accent is worse than none)
        a = None
    if meta.get('lang') == 'fr':   # design accents only exist for English text
        a = None
    ins = ', '.join(x for x in (gender, age, pitch, f'{a} accent' if a else None) if x)
    return 'design', ins, f'design:{ins}'


def load_pools(prompts_dir):
    pools = {}
    if not prompts_dir:
        return pools
    with open(os.path.join(prompts_dir, 'prompts.jsonl'), encoding='utf-8') as f:
        for l in f:
            if l.strip():
                p = json.loads(l)
                p['wav'] = os.path.join(prompts_dir, p['wav'])
                pools.setdefault(p['lang'], []).append(p)
    return pools


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--num', type=int, default=1000)
    ap.add_argument('--prompts', default=None, help='dir with prompts.jsonl from scripts/build_omni_prompts.py')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--num-step', type=int, default=16)
    ap.add_argument('--fr-keep', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--speed-shift', type=float, default=0.0,
                    help='added to the sampled speaking rate (real ATC runs ~4.8 words/s of active speech)')
    ap.add_argument('--prefix', default='omni')
    ap.add_argument('--qc-model', default='nvidia/nemotron-3.5-asr-streaming-0.6b', help="'' to disable inline ASR QC")
    a = ap.parse_args(argv)

    import torch
    from omnivoice import OmniVoice
    from tsa import atc_text as T, gen as G3

    os.makedirs(os.path.join(a.out, 'audio'), exist_ok=True)
    man_path = os.path.join(a.out, 'manifest.jsonl')
    done = set()
    if os.path.exists(man_path):
        with open(man_path, encoding='utf-8') as f:
            done = {json.loads(l)['uid'] for l in f if l.strip()}
    model = OmniVoice.from_pretrained('k2-fsa/OmniVoice', device_map='cuda:0', dtype=torch.float16)
    sr_out = getattr(model, 'sampling_rate', 24000)
    pools = load_pools(a.prompts)
    qc = None
    if a.qc_model:                      # inline ASR round-trip: every row gets qc_wer (trainer filters on it)
        sys.path.insert(0, _HERE)
        import eval_asr as E
        from atc_norm import norm as _norm
        from tsa import metrics4 as M4
        qc = E.load_model(a.qc_model)
    print('prompt pools:', {k: len(v) for k, v in pools.items()}, flush=True)
    vcache = {}

    def clone_prompt(p):
        if p['wav'] not in vcache:
            y, sr = sf.read(p['wav'], dtype='float32')
            if sr != sr_out:
                y = soxr.resample(y, sr, sr_out).astype(np.float32)
            vcache[p['wav']] = model.create_voice_clone_prompt(ref_audio=(torch.from_numpy(y)[None], sr_out),
                                                               ref_text=p['text'])
        return vcache[p['wav']]

    man = open(man_path, 'a', encoding='utf-8')
    queues = {'clone': [], 'design': []}
    n_ok, idx, t0 = len(done), 0, time.time()

    def flush(mode):
        nonlocal n_ok
        q = queues[mode]
        if not q:
            return
        kw = dict(text=[x['tts'] for x in q], speed=[x['speed'] for x in q], num_step=a.num_step)
        if mode == 'clone':
            kw['voice_clone_prompt'] = [clone_prompt(x['voice']) for x in q]
        else:
            kw['instruct'] = [x['voice'] for x in q]
        try:
            with torch.inference_mode():
                wavs = model.generate(**kw)
        except Exception as e:                  # one bad item must not kill the batch run
            print('batch failed:', repr(e)[:200], flush=True)
            queues[mode] = []
            return
        ys = []
        for w in wavs:
            w = np.asarray(w, np.float32).reshape(-1)
            y = soxr.resample(w, sr_out, 16000).astype(np.float32) if w.size >= 0.5 * sr_out else None
            ys.append(None if y is None else y / (np.abs(y).max() + 1e-9) * 0.9)
        qcw = [None] * len(q)
        if qc is not None:
            for lg in sorted({LANG_TAG[x['lang']] for x in q}):
                ix = [i for i, x in enumerate(q) if LANG_TAG[x['lang']] == lg and ys[i] is not None]
                if ix:
                    hs = E.transcribe(qc[0], qc[1], [ys[i] for i in ix], 13, lg, 48)
                    for i, h in zip(ix, hs):
                        ref = _norm(q[i]['text']).split()
                        qcw[i] = round(M4.wer_counts(ref, _norm(h).split())[0] / max(1, len(ref)), 3)
        for x, y, qw in zip(q, ys, qcw):
            if y is None:
                continue
            fn = os.path.join(a.out, 'audio', f'{x["uid"]}.flac')
            sf.write(fn, y, 16000, subtype='PCM_16')
            man.write(json.dumps({'audio_filepath': fn, 'clean': fn, 'always_fly': True, 'duration': round(len(y) / 16000, 3),
                                  'text': x['text'], 'tts': x['tts'], 'target_lang': LANG_TAG[x['lang']], 'lang': x['lang'],
                                  'role': x['role'], 'scenario': x['scenario'], 'voice': x['label'], 'speed': x['speed'],
                                  'uid': x['uid'], 'engine': 'omnivoice', 'qc_wer': qw}) + '\n')
            n_ok += 1
        man.flush()
        queues[mode] = []
        el = time.time() - t0
        print(f'{n_ok}/{a.num} utts | {el / 60:.1f} min', flush=True)

    while n_ok < a.num:
        uid = f'{a.prefix}{a.seed}_{idx:07d}'
        idx += 1
        if uid in done:
            continue
        rng = random.Random(f'{a.prefix}-{a.seed}-{idx}')
        text, segs, meta = T.sample(T.Gen(f'{a.prefix}-{a.seed}-{idx}'))
        lang = meta['lang']
        if not text.strip() or (lang == 'fr' and rng.random() > a.fr_keep):
            continue
        meta['text'] = text
        acc = G3.choose_accent(meta, meta.get('cs_home', 'eu'), rng)
        if lang == 'fr':
            acc = 'fr' if acc in ('fr', 'native') else acc
        mode, voice, label = pick_voice(acc, meta, rng, pools)
        sp = a.speed_shift + (rng.uniform(1.0, 1.25) if meta['role'] == 'atco' else rng.uniform(0.95, 1.2))
        queues[mode].append({'uid': uid, 'tts': tts_text(segs, lang), 'text': text, 'lang': lang, 'role': meta['role'],
                             'scenario': meta.get('scenario'), 'voice': voice, 'label': label, 'speed': round(sp, 3)})
        if len(queues[mode]) >= a.batch:
            flush(mode)
    for m in ('clone', 'design'):
        flush(m)
    man.close()
    print('done', n_ok, flush=True)


if __name__ == '__main__':
    main()
