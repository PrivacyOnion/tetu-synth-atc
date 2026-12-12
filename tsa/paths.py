"""Centralized path configuration for Tetu Synth ATC (TSA).

Every path defaults to a location relative to the repository root (or the system
temporary directory) and can be overridden via TSA_* (or legacy ATC_*) env vars.
"""
import os
import sys
import tempfile

TSA_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TSA_DIR)
_REPO_DATA = os.path.join(ROOT, 'data')
_PKG_DATA = os.path.join(TSA_DIR, '_data')
DATA_DIR = _REPO_DATA if os.path.isdir(_REPO_DATA) else _PKG_DATA
SCRIPTS_DIR = os.path.join(ROOT, 'scripts')


def ensure_root_on_path():
    for d in (TSA_DIR, ROOT):
        if d not in sys.path:
            sys.path.insert(0, d)


def _env_path(var, *default_parts, legacy_var=None):
    val = os.environ.get(var) or (os.environ.get(legacy_var) if legacy_var else None)
    if val:
        return os.path.abspath(os.path.expanduser(val))
    return os.path.join(ROOT, *default_parts)


MODELS_DIR = _env_path('TSA_MODELS_DIR', 'models', legacy_var='ATC_MODELS_DIR')
EVAL_DIR = _env_path('TSA_EVAL_DIR', 'evaldata', legacy_var='ATC_EVAL_DIR')
EVAL_OUT_DIR = _env_path('TSA_EVAL_OUT_DIR', 'eval_out', legacy_var='ATC_EVAL_OUT_DIR')
ITER_DIR = _env_path('TSA_ITER_DIR', 'iter', legacy_var='ATC_ITER_DIR')
REF_DIR = _env_path('TSA_REF_DIR', 'data', 'ref', legacy_var='ATC_REF_DIR')
DL_DIR = _env_path('TSA_DL_DIR', 'dl_uwb', legacy_var='ATC_DL_DIR')
VOX_PARQUET = _env_path('TSA_VOX_PARQUET', 'dl_vox', 'fr_test0.parquet', legacy_var='ATC_VOX_PARQUET')
VOX_REFS_DIR = _env_path('TSA_VOX_REFS_DIR', 'vox_refs', legacy_var='ATC_VOX_REFS_DIR')
VOX_REFS2_DIR = _env_path('TSA_VOX_REFS2_DIR', 'vox_refs2', legacy_var='ATC_VOX_REFS2_DIR')
VOX_REFS2_FAST_DIR = _env_path('TSA_VOX_REFS2_FAST_DIR', 'vox_refs2_fast', legacy_var='ATC_VOX_REFS2_FAST_DIR')
ZIPS_DIR = _env_path('TSA_ZIPS_DIR', 'zips', legacy_var='ATC_ZIPS_DIR')
WORK_DIR = _env_path('TSA_WORK_DIR', 'work', legacy_var='ATC_WORK_DIR')
OUT_DIR = _env_path('TSA_OUT_DIR', 'output', legacy_var='ATC_OUT_DIR')

_tmp_env = os.environ.get('TSA_TMP_DIR') or os.environ.get('ATC_TMP_DIR')
TMP_DIR = os.path.abspath(os.path.expanduser(_tmp_env)) if _tmp_env else tempfile.gettempdir()

_CB_SUBDIR = ('Scripts', 'python.exe') if os.name == 'nt' else ('bin', 'python')
CB_PYTHON = (
    os.environ.get('TSA_CB_PYTHON')
    or os.environ.get('ATC_CB_PYTHON')
    or os.path.join(ROOT, 'venv_cb', *_CB_SUBDIR)
)
SPEAKERS_FILE = os.path.join(DATA_DIR, 'speakers.json')
VOX_REFS2_CSV = os.path.join(DATA_DIR, 'vox_refs2.csv')
MODEL_LIST = os.path.join(DATA_DIR, 'model_list.txt')


def read_json(path):
    import json
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def write_json(path, obj, **kwargs):
    import json
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, **kwargs)


def iter_dir(tag):
    return os.path.join(ITER_DIR, tag)


def eval_parquet(style):
    if style == 'atco2':
        name = 'atco2.parquet'
    elif style == 'uwb':
        name = 'uwb_test.parquet'
    else:
        raise ValueError(f"No real held-out eval parquet for style '{style}' (expected 'atco2' or 'uwb')")
    return os.path.join(EVAL_DIR, name)


def ref_file(name):
    return os.path.join(REF_DIR, name)
