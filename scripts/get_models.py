"""Download the 56 Piper/VITS voices (sherpa-onnx release) listed in model_list.txt into $ATC_MODELS_DIR (default ./models)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../tsa")))
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import os, glob, subprocess
from concurrent.futures import ThreadPoolExecutor
import paths as P
MODELS = P.MODELS_DIR
os.makedirs(MODELS, exist_ok=True)
LIST = [l.strip() for l in open(P.MODEL_LIST) if l.strip()]

def dl(m):
    if glob.glob(f'{MODELS}/{m}/*.onnx'):
        return m, True
    url = f'https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/{m}.tar.bz2'
    for _ in range(3):
        r = subprocess.run(['bash', '-c', f'curl -sL --retry 3 --max-time 900 "{url}" | tar xj -C "{MODELS}"'])
        if r.returncode == 0 and glob.glob(f'{MODELS}/{m}/*.onnx'):
            return m, True
    return m, False

with ThreadPoolExecutor(6) as ex:
    res = list(ex.map(dl, LIST))
print(sum(ok for _, ok in res), 'of', len(res), 'voices ready in', MODELS, '- failed:', [m for m, ok in res if not ok])

# v4: multi-speaker French voice from the Piper voice collection (Hugging Face)
HF = 'https://huggingface.co/rhasspy/piper-voices/resolve/main/fr/fr_FR/mls/medium/'
d = os.path.join(MODELS, 'vits-piper-fr_FR-mls-medium')
os.makedirs(d, exist_ok=True)
for f in ('fr_FR-mls-medium.onnx', 'fr_FR-mls-medium.onnx.json'):
    if not os.path.exists(os.path.join(d, f)):
        subprocess.run(['curl', '-sL', '--retry', '3', '-o', os.path.join(d, f), HF + f])
print('fr_FR-mls-medium:', 'ok' if os.path.exists(os.path.join(d, 'fr_FR-mls-medium.onnx')) else 'FAILED')
