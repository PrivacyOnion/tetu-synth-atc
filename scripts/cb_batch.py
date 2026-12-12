"""French voices with Chatterbox Multilingual (runs in its own venv: torch 2.6).
usage: venv_cb/bin/python cb_batch.py jobs.jsonl OUT_DIR
jobs.jsonl: {"id":..., "tts":..., "ref":<wav path>, "exaggeration":..., "cfg":..., "seed":...}
writes OUT_DIR/<id>.wav (24 kHz) and appends OUT_DIR/done.jsonl; resumable."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../tsa")))
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import sys, os, json, time, random
import torch, numpy as np, soundfile as sf

torch.set_num_threads(int(os.environ.get('CB_THREADS', '2')))
DEVICE = os.environ.get('CB_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
JOBS, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
done = set()
done_path = os.path.join(OUT, 'done.jsonl')
if os.path.exists(done_path):
    with open(done_path, encoding='utf-8') as f:
        for l in f:
            if not l.strip():
                continue
            row = json.loads(l)
            if row.get('ok') is True and os.path.exists(os.path.join(OUT, f"{row['id']}.wav")):
                done.add(row['id'])
with open(JOBS, encoding='utf-8') as f:
    jobs = [json.loads(l) for l in f if l.strip()]
jobs = [j for j in jobs if j['id'] not in done]
if not jobs:
    print('@@DONE 0.0 (all jobs already completed)', flush=True)
    sys.exit(0)
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
T0 = time.time()
model = ChatterboxMultilingualTTS.from_pretrained(device=DEVICE)
print('@@LOADED', DEVICE, round(time.time() - T0), len(jobs), 'jobs', flush=True)
with open(done_path, 'a', encoding='utf-8') as log:
    for j in jobs:
        t1 = time.time()
        seed = int(j.get('seed', 0))
        random.seed(seed); np.random.seed(seed % (2**32 - 1)); torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        try:
            wav = model.generate(j['tts'], language_id=j.get('lang', 'fr'), audio_prompt_path=j['ref'],
                                 exaggeration=float(j.get('exaggeration', 0.5)), cfg_weight=float(j.get('cfg', 0.5)),
                                 temperature=float(j.get('temperature', 0.8)))
            y = wav.squeeze().cpu().numpy().astype(np.float32)
            sf.write(os.path.join(OUT, f"{j['id']}.wav"), y, model.sr, subtype='PCM_16')
            rec = dict(id=j['id'], ok=True, dur=round(len(y) / model.sr, 3), sec=round(time.time() - t1, 1))
        except Exception as e:
            rec = dict(id=j['id'], ok=False, err=repr(e)[:200])
        log.write(json.dumps(rec, ensure_ascii=False) + '\n'); log.flush()
        print('@@J', rec, flush=True)
print('@@DONE', round((time.time() - T0) / 60, 1), flush=True)
