"""Download active Piper/VITS voices (sherpa-onnx release) listed in model_list.txt into $TSA_MODELS_DIR (default ./models).

By default, downloads only the 21 active English models used by tsa/gen4.py (excluding unused legacy v3 / low models).
Pass --all to download all 56 catalog models plus fr_FR-mls-medium.
Pure-Python cross-platform downloader (works on Linux, macOS, and Windows without bash/curl/tar).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../tsa")))
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import argparse, os, glob, tarfile, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import paths as P

MODELS = P.MODELS_DIR
os.makedirs(MODELS, exist_ok=True)
with open(P.MODEL_LIST, encoding='utf-8') as f:
    ALL_MODELS = [l.strip() for l in f if l.strip()]

_DROP = ('-low', '-x_low', 'coqui')
ACTIVE_EN_MODELS = [
    m for m in ALL_MODELS
    if (m.startswith('vits-piper-en_US-') or m.startswith('vits-piper-en_GB-'))
    and not any(d in m for d in _DROP)
]


def _download_file(url, dst, retries=3, timeout=300):
    req = urllib.request.Request(url, headers={'User-Agent': 'tetu-synth-atc/1.0'})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(dst, 'wb') as out:
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    out.write(chunk)
            return True
        except Exception as e:
            if attempt + 1 == retries:
                print(f'WARN download failed for {url}: {e}', flush=True)
            else:
                time.sleep(2 * (attempt + 1))
    return False


def _safe_extract_tar(tar_path, dest_dir):
    dest_abs = os.path.abspath(dest_dir)
    with tarfile.open(tar_path, 'r:bz2') as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise ValueError(f'Unsafe tar link member: {member.name}')
            target = os.path.abspath(os.path.join(dest_abs, member.name))
            if not (target == dest_abs or target.startswith(dest_abs + os.sep)):
                raise ValueError(f'Unsafe tar member path: {member.name}')
        try:
            tf.extractall(dest_abs, filter='data')
        except TypeError:
            tf.extractall(dest_abs)


def dl(m):
    if glob.glob(os.path.join(MODELS, m, '*.onnx')):
        return m, True
    url = f'https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/{m}.tar.bz2'
    for attempt in range(3):
        fd, tmp_path = tempfile.mkstemp(suffix='.tar.bz2', dir=MODELS)
        os.close(fd)
        try:
            if _download_file(url, tmp_path, retries=1, timeout=900):
                _safe_extract_tar(tmp_path, MODELS)
                if glob.glob(os.path.join(MODELS, m, '*.onnx')):
                    return m, True
        except Exception as e:
            if attempt == 2:
                print(f'WARN extract failed for {m}: {e}', flush=True)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        time.sleep(2 * (attempt + 1))
    return m, False


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Download Piper/VITS ONNX voice models for TSA.')
    ap.add_argument('--all', action='store_true', help='Download all 56 legacy catalog models + fr_FR-mls-medium (default: 21 active EN models)')
    args = ap.parse_args()
    target_list = ALL_MODELS if args.all else ACTIVE_EN_MODELS
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(dl, target_list))
    print(sum(ok for _, ok in res), 'of', len(res), 'voices ready in', MODELS, '- failed:', [m for m, ok in res if not ok])

    if args.all:
        # Optional multi-speaker French Piper voice (only needed for legacy Piper FR, not Chatterbox)
        HF = 'https://huggingface.co/rhasspy/piper-voices/resolve/main/fr/fr_FR/mls/medium/'
        d = os.path.join(MODELS, 'vits-piper-fr_FR-mls-medium')
        os.makedirs(d, exist_ok=True)
        for fn in ('fr_FR-mls-medium.onnx', 'fr_FR-mls-medium.onnx.json'):
            dst = os.path.join(d, fn)
            if not os.path.exists(dst):
                tmp_dst = dst + '.tmp'
                if _download_file(HF + fn, tmp_dst, retries=3, timeout=300):
                    os.replace(tmp_dst, dst)
                elif os.path.exists(tmp_dst):
                    os.remove(tmp_dst)
        print('fr_FR-mls-medium:', 'ok' if os.path.exists(os.path.join(d, 'fr_FR-mls-medium.onnx')) else 'FAILED')
