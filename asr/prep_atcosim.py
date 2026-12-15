"""Real-voice / synthetic-channel source: ATCOSIM (clean, real controller speech, ~10 h) -> FLAC + manifest.

Rows carry `always_fly: true`, so the training loader ALWAYS passes them through a fresh tsa.radio4 VHF AM channel
(atco2 / uwb / wild): real human prosody, disfluencies and accents + TSA's physical radio model.
ATCOSIM is neither ATCO2 nor UWB-ATCC (no evaluation leakage).

usage: python asr/prep_atcosim.py /content/atcosim
"""
import io
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import numpy as np
import soundfile as sf

from atc_norm import norm


def main(out):
    import pandas as pd
    from huggingface_hub import list_repo_files, hf_hub_download
    adir = os.path.join(out, 'audio')
    os.makedirs(adir, exist_ok=True)
    rows = []
    files = [f for f in list_repo_files('Jzuluaga/atcosim_corpus', repo_type='dataset') if f.endswith('.parquet')]
    for fp in files:
        df = pd.read_parquet(hf_hub_download('Jzuluaga/atcosim_corpus', fp, repo_type='dataset'))
        for _, r in df.iterrows():
            text = norm(r['text'])
            if not text:
                continue
            y, sr = sf.read(io.BytesIO(r['audio']['bytes']), dtype='float32')
            if y.ndim > 1:
                y = y.mean(1)
            if sr != 16000:
                import soxr
                y = soxr.resample(y, sr, 16000).astype(np.float32)
            fn = os.path.join(adir, f"{len(rows):06d}.flac")
            sf.write(fn, y / (np.abs(y).max() + 1e-9) * 0.9, 16000, subtype='PCM_16')
            rows.append({'audio_filepath': fn, 'clean': fn, 'always_fly': True, 'duration': round(len(y) / 16000, 3),
                         'text': text, 'target_lang': 'en-US', 'lang': 'en', 'role': 'atco', 'src': 'atcosim'})
    with open(os.path.join(out, 'manifest.jsonl'), 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    print(f'{len(rows)} rows, {sum(r["duration"] for r in rows) / 3600:.2f} h; sample: {rows[0]["text"]!r}')


if __name__ == '__main__':
    main(sys.argv[1])
