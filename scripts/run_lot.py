"""Bilingual test lot runner: French from fr_gen + Chatterbox (voice prompts picked for radio-like delivery), clean-voice
post-processing (fr_post: trim with margins, breaths and long gaps replaced by short pauses, atempo to a syllable-rate
target), a phoneme-level quality gate with up to 3 attempts, then the radio4 channel. English: the approved baseline
voices, re-rendered through the current radio4 channel.

usage: run_lot.py voices|repost|final TAG EN_SRC_TAG N_FR RECIPE_JSON
RECIPE_JSON: {"exag": [lo, hi], "cfg": [lo, hi], "temp": 0.7, "fast": 1.2, "p_fast": 0.3, "cfg_fast": [lo, hi],
              "p_female": 0.35, "per_max": 0.15}
voices: French items, Chatterbox attempts, gate (writes items.json and cand/) ; repost: redo the clean post-processing
and the gate on the existing attempts, then new attempts for the items that now fail ; final: channel, English, report.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../tsa")))
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import os, sys, json, re, subprocess, unicodedata, csv, shutil
import numpy as np, soundfile as sf, soxr
import paths as P
import fr_gen as F, fr_post as FP, fr_quality as Q, audit_audio as A, radio4 as R4, metrics4 as M, tstretch as TS

PHASE, TAG, EN_TAG, NFR = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
RC = json.loads(sys.argv[5])
D = P.iter_dir(TAG)
EN_D = P.iter_dir(EN_TAG)
os.makedirs(os.path.join(D, 'clean'), exist_ok=True)
os.makedirs(os.path.join(D, 'cand'), exist_ok=True)
VENV = P.CB_PYTHON

# ------------------------------------------------------------------ voice prompts
REFS_CSV = os.path.join(P.VOX_REFS2_DIR, 'refs2.csv')
if not os.path.exists(REFS_CSV):
    REFS_CSV = P.VOX_REFS2_CSV
with open(REFS_CSV, encoding='utf-8') as _f:
    R = list(csv.DictReader(_f))
def _passes_vox(r):
    t20_raw = r.get('t20', '')
    t20 = float(t20_raw) if str(t20_raw).strip() not in ('', 'nan', 'None') else 999.0
    seg_dur = float(r.get('seg_dur', 5.0) or 5.0)
    return (float(r['f0_sd']) <= 3.2 and 5.0 <= float(r['art_rate']) <= 9.0 and float(r['sig']) >= 3.3
            and float(r['bak']) >= 3.5 and float(r['pause_frac']) <= 0.22 and t20 <= 85.0 and seg_dur >= 4.5)


POOL = [r for r in R if _passes_vox(r)]
if os.path.isdir(P.VOX_REFS2_DIR):
    avail = [r for r in POOL if os.path.exists(os.path.join(P.VOX_REFS2_DIR, r['file']))]
    if avail:
        POOL = avail
FAST = float(RC.get('fast', 1.0))
P_FAST = float(RC.get('p_fast', 1.0 if FAST != 1.0 else 0.0))
FAST_DIR = os.path.join(P.VOX_REFS2_FAST_DIR, f'x{FAST:.2f}_rb') if FAST != 1.0 else P.VOX_REFS2_FAST_DIR
if FAST != 1.0:
    os.makedirs(FAST_DIR, exist_ok=True)
    for r in POOL:
        fp = os.path.join(FAST_DIR, r['file'])
        src = os.path.join(P.VOX_REFS2_DIR, r['file'])
        if not os.path.exists(fp) and os.path.exists(src):
            y, sr = sf.read(src, dtype='float32')
            z = TS.stretch(y, FAST, 'rb', sr)
            sf.write(fp, z / (np.abs(z).max() + 1e-9) * 0.5, sr, subtype='PCM_16')


def ref_path(r, fast):
    return os.path.join(FAST_DIR if fast else P.VOX_REFS2_DIR, r['file'])


usage = {r['file']: 0 for r in POOL}


def pick_ref(gender, rng, avoid=()):
    cand = [r for r in POOL if r['gender'] == gender and r['file'] not in avoid]
    if not cand:
        cand = [r for r in POOL if r['gender'] == gender] or POOL
    m = min(usage[r['file']] for r in cand)
    cand = [r for r in cand if usage[r['file']] == m]                   # spread voices before reusing any
    scores = np.clip(np.array([float(r['score']) for r in cand], dtype=np.float64), -10.0, 10.0)
    w = np.exp((scores - scores.max()) / 2.0); w /= w.sum()
    r = cand[rng.choice(len(cand), p=w)]
    usage[r['file']] += 1
    return r


# ------------------------------------------------------------------ items (balanced role x style)
if PHASE in ('final', 'repost'):
    items = P.read_json(f'{D}/items.json')
    for it in items:
        for r_ in it['refs']:
            if r_ in usage:
                usage[r_] += 1
items_new, count = [], {}
for i in range(NFR if PHASE == 'voices' else 0):
    seed = 5100 + i
    s = F.sample(seed)
    rng = np.random.default_rng([seed, 1])
    k = (s['role'], 'atco2')
    style = 'atco2' if count.get(k, 0) <= count.get((s['role'], 'uwb'), 0) else 'uwb'
    count[(s['role'], style)] = count.get((s['role'], style), 0) + 1
    gender = 'female' if rng.random() < RC.get('p_female', 0.35) else 'male'
    r = pick_ref(gender, rng)
    items_new.append(dict(id=f'fr{i + 1:02d}', seed=seed, style=style, gender=gender, refs=[r['file']], cands=[], **s))
if PHASE == 'voices':
    items = items_new
    P.write_json(f'{D}/items.json', items, ensure_ascii=False, indent=1)

SYL = {it['id']: A.n_syll(ipa) for it, ipa in zip(items, A.phonemes([it['tts'] for it in items], 'fr'))}


def post(y24, sr, it, k):
    rng = np.random.default_rng([it['seed'], 9, k])
    y = soxr.resample(y24, sr, 16000).astype(np.float32)
    cut = FP.truncated(y)
    y = FP.trim(y, rng)
    y, n_gap, n_breath = FP.regap(y, rng)
    e = A.frames_db(y)
    s, _ = A.speech_mask(e, True)
    sp = np.where(s)[0]
    span = (sp[-1] + 1 - sp[0]) * 0.01 if len(sp) > 5 else len(y) / 16000
    rate0 = SYL[it['id']] / max(span, 0.1)
    target = float(np.clip(rng.normal(5.3 if it['role'] == 'atco' else 5.1, 0.5), 4.3, 6.3))
    f = float(np.clip(target / rate0, 1.0, 1.3))
    y = FP.tempo(y, f)
    return y, dict(rate0=round(rate0, 2), tempo=round(f, 3), rate=round(rate0 * f, 2), gaps=n_gap, breaths=n_breath, truncated=cut)


def score(it, c):
    fp = f"{D}/cand/{it['id']}_c{c['k']}.wav"
    if not os.path.exists(fp):
        c['per'] = 9
        return
    y24, sr = sf.read(fp, dtype='float32')
    y, pinfo = post(y24, sr, it, c['k'])
    hyp = Q.asr(y)
    c.update(pinfo, hyp=hyp, per=round(Q.per(it['tts'], hyp), 3), wer=round(Q.wer(it['text'], hyp)[0], 3))
    sf.write(f"{D}/cand/{it['id']}_c{c['k']}_post.wav", y, 16000, subtype='PCM_16')
    if c['per'] <= PER_MAX and not c['truncated']:
        it['ok'] = True
    print('@@', it['id'], c['k'], c['ref'], f"per {c['per']:.3f} wer {c['wer']:.2f} rate0 {pinfo['rate0']} tempo {pinfo['tempo']} "
          f"breaths {pinfo['breaths']} cut {int(c['truncated'])} | {hyp[:60]}", flush=True)


def rank(c):          # best attempt: not clipped, then fewest phoneme errors
    return (bool(c.get('truncated', False)), c.get('per', 9))


PER_MAX = float(RC.get('per_max', 0.2))
start = 0
if PHASE == 'repost':
    for it in items:
        it['ok'] = False
        for c in it['cands']:
            score(it, c)
    all_ks = [c['k'] for it in items for c in it['cands']]
    start = (1 + max(all_ks)) if all_ks else 0
    P.write_json(f'{D}/items.json', items, ensure_ascii=False, indent=1)
for rnd in range(start, start + 3 if PHASE == 'voices' else (start + 2 if PHASE == 'repost' else 0)):
    pend = [it for it in items if not it.get('ok')]
    if not pend:
        break
    jobs = []
    for it in pend:
        rng = np.random.default_rng([it['seed'], 2, rnd])
        if it['cands']:                               # new attempt: another voice of the same gender
            it['refs'].append(pick_ref(it['gender'], rng, avoid=set(it['refs']))['file'])
        ref = next(r for r in POOL if r['file'] == it['refs'][-1])
        fast = rng.random() < P_FAST
        ex = float(rng.uniform(*RC['exag'])); cfg = float(rng.uniform(*(RC['cfg_fast'] if fast else RC['cfg'])))
        it['cands'].append(dict(k=rnd, ref=ref['file'], fast=bool(fast), exaggeration=round(ex, 3), cfg=round(cfg, 3)))
        jobs.append(dict(id=f"{it['id']}_c{rnd}", tts=it['tts'], ref=ref_path(ref, fast), exaggeration=ex, cfg=cfg,
                         temperature=RC.get('temp', 0.7), seed=it['seed'] * 10 + rnd))
    jp = f'{D}/jobs_r{rnd}.jsonl'
    with open(jp, 'w', encoding='utf-8') as f:
        for j in jobs:
            f.write(json.dumps(j, ensure_ascii=False) + '\n')
    print(f'@@ROUND {rnd}: {len(jobs)} jobs', flush=True)
    with open(f'{D}/cb_r{rnd}.log', 'w', encoding='utf-8') as log_f:
        subprocess.run([VENV, os.path.join(P.SCRIPTS_DIR, 'cb_batch.py'), jp, os.path.join(D, 'cand')], check=True,
                       env={**os.environ, 'CB_THREADS': os.environ.get('CB_THREADS', '2')}, stdout=log_f, stderr=subprocess.STDOUT)
    for it in pend:
        score(it, it['cands'][-1])
    P.write_json(f'{D}/items.json', items, ensure_ascii=False, indent=1)

if PHASE in ('voices', 'repost'):
    sys.exit(0)
# ------------------------------------------------------------------ finalize French
chans = {s: R4.Channel(style=s) for s in ('atco2', 'uwb', 'wild')}
rows, metas = [], []
for n, it in enumerate(items):
    valid_cands = [c for c in it['cands'] if os.path.exists(f"{D}/cand/{it['id']}_c{c['k']}_post.wav")]
    if not valid_cands:
        print(f"WARN skipping {it['id']}: no valid candidate WAV found", flush=True)
        continue
    c = min(valid_cands, key=rank)
    y, _ = sf.read(f"{D}/cand/{it['id']}_c{c['k']}_post.wav", dtype='float32')
    rng = np.random.default_rng([it['seed'], 5])
    # Chatterbox French is ~2-4 dB brighter above 2 kHz than the English voices the channel was calibrated with
    # (ltas of the clean voices); level that before the radio so French is as hard to understand as the real radio
    z, cinfo = chans[it['style']](R4._shelf(y, 2000, -2.5, True).astype(np.float32), rng, role=it['role'])
    hyp_r = Q.asr(z)
    wr, er, nn = Q.wer(it['text'], hyp_r)
    wc, ec, _ = Q.wer(it['text'], c['hyp'])
    slug = re.sub(r'[^a-z0-9]+', '-', unicodedata.normalize('NFKD', it['text']).encode('ascii', 'ignore').decode().lower())[:48].strip('-')
    name = f"{n + 1:02d}_fr_{'pilote' if it['role'] == 'pilot' else 'controleur'}_{it['style']}_{slug}"
    sf.write(f'{D}/{name}.wav', z, 16000, subtype='PCM_16')
    sf.write(f'{D}/clean/{name}.wav', y, 16000, subtype='PCM_16')
    mc, mr = Q.mos(y), Q.mos(z)
    spk = c['ref'].replace('.wav', '')
    meta = dict(id=it['id'], text=it['text'], lang='fr', role=it['role'], style=it['style'], kind=it['kind'], scenario=it['scenario'],
                tts=dict(engine='chatterbox-multilingual', voice='voxpopuli-fr', speaker=spk, voice_label='fr_native', tts_text=it['tts'],
                         exaggeration=c['exaggeration'], cfg=c['cfg'], temperature=RC.get('temp', 0.7), prompt_speed=FAST if c.get('fast') else 1.0,
                         prompt_fast=c.get('fast', False), tempo=c['tempo'], syl_rate=c['rate'], attempts=len(it['cands']), per=c['per'],
                         breaths_removed=c['breaths']),
                channel=cinfo, version=TAG)
    metas.append(meta)
    rows.append(dict(name=name, text=it['text'], hyp_clean=c['hyp'], hyp_radio=hyp_r, wer_clean=round(wc, 2), wer_radio=round(wr, 2),
                     per_clean=c['per'], voice='voxpopuli-fr', speaker=spk, label='fr_native', wps=c['rate'], ls=c['tempo'], ns=0,
                     sig_clean=round(mc['sig_mos'], 2), sig_radio=round(mr['sig_mos'], 2), bak_radio=round(mr['bak_mos'], 2),
                     scene=cinfo.get('scene'), alc_gr=cinfo.get('alc_gr_db'), cnr=cinfo.get('cnr'), e_clean=ec, e_radio=er, n=nn,
                     chan=M.measure(z), style=it['style'], attempts=len(it['cands'])))
    print('@@FR', name, f"per {c['per']} wer_c {wc:.2f} wer_r {wr:.2f} attempts {len(it['cands'])}", flush=True)

# ------------------------------------------------------------------ English: v4.8 voices through the current channel
from transformers import Wav2Vec2Processor, AutoModelForCTC
import torch
EN_ID = 'Jzuluaga/wav2vec2-large-960h-lv60-self-en-atc-uwb-atcc-and-atcosim'
pe, me = Wav2Vec2Processor.from_pretrained(EN_ID), AutoModelForCTC.from_pretrained(EN_ID).eval()


def asr_en(x):
    x = np.asarray(x, np.float32); x = x / (np.abs(x).max() + 1e-9) * 0.9
    x = np.concatenate([np.zeros(4800, np.float32), x, np.zeros(3200, np.float32)])
    with torch.no_grad():
        return pe.batch_decode(me(pe(x, sampling_rate=16000, return_tensors='pt').input_values).logits.argmax(-1))[0].lower()


en_rep = P.read_json(os.path.join(EN_D, 'report.json'))
en_meta = P.read_json(os.path.join(EN_D, 'meta.json'))
for k, (r_, m_) in enumerate(zip(en_rep['samples'], en_meta)):
    if m_['lang'] != 'en':
        continue
    y, _ = sf.read(os.path.join(EN_D, 'clean', f"{r_['name']}.wav"), dtype='float32')
    z, cinfo = chans[m_['style']](y, np.random.default_rng([k, 55, 51]), role=m_['role'])
    hyp = asr_en(z)
    e, nn = M.wer_counts(M.norm_words(m_['text'], 'en'), M.norm_words(hyp, 'en'))
    mr = Q.mos(z)
    shutil.copy(os.path.join(EN_D, 'clean', f"{r_['name']}.wav"), os.path.join(D, 'clean', f"{r_['name']}.wav"))
    sf.write(f"{D}/{r_['name']}.wav", z, 16000, subtype='PCM_16')
    r2 = dict(r_, hyp_radio=hyp, wer_radio=round(e / max(1, nn), 2), sig_radio=round(mr['sig_mos'], 2), bak_radio=round(mr['bak_mos'], 2),
              scene=cinfo.get('scene'), alc_gr=cinfo.get('alc_gr_db'), cnr=cinfo.get('cnr'), e_radio=e, n=nn, chan=M.measure(z),
              style=m_['style'])
    m2 = dict(m_, channel=cinfo, version=TAG)
    rows.append(r2); metas.append(m2)
    print('@@EN', r_['name'][:50], 'wer_r', r2['wer_radio'], flush=True)

fr = [r for r in rows if '_fr_' in r['name']]
en = [r for r in rows if '_en_' in r['name']]
rep = dict(tag=TAG, n=len(rows), recipe=RC,
           samples=[{k: v for k, v in r.items() if k not in ('chan', 'e_clean', 'e_radio', 'n', 'style')} for r in rows])
if fr:
    rep['wer_clean_fr'] = round(100 * sum(r['e_clean'] for r in fr) / max(1, sum(r['n'] for r in fr)), 1)
    rep['wer_radio_fr'] = round(100 * sum(r['e_radio'] for r in fr) / max(1, sum(r['n'] for r in fr)), 1)
    rep['per_clean_fr'] = round(100 * float(np.mean([r['per_clean'] for r in fr])), 1)
    rep['sig_clean_fr'] = round(float(np.median([r['sig_clean'] for r in fr])), 2)
    rep['attempts_fr'] = round(float(np.mean([r['attempts'] for r in fr])), 2)
if en:
    rep['wer_radio_en'] = round(100 * sum(r['e_radio'] for r in en) / max(1, sum(r['n'] for r in en)), 1)
for st in ('atco2', 'uwb'):
    sel = [r for r in rows if r['style'] == st]
    if sel:
        rep[f'{st}_sig_radio'] = round(float(np.median([r['sig_radio'] for r in sel])), 2)
        rep[f'{st}_bak_radio'] = round(float(np.median([r['bak_radio'] for r in sel])), 2)
        rep[f'{st}_chan'] = M.summarize([r['chan'] for r in sel])
P.write_json(f'{D}/report.json', rep, indent=1, ensure_ascii=False, default=float)
P.write_json(f'{D}/meta.json', metas, indent=1, ensure_ascii=False, default=str)
print('@@REPORT', json.dumps({k: v for k, v in rep.items() if k not in ('samples',)}, ensure_ascii=False, default=float))
