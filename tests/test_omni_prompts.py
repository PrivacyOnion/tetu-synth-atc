"""Offline VoxPopuli selection and resume checks."""
import io
import json
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from scripts import build_omni_prompts as prompts


def fake_audio(seconds=6, noise=0.002):
    sr = 16000
    t = np.arange(sr * seconds) / sr
    y = np.random.default_rng(42).normal(0, noise, len(t))
    active = (t >= 0.5) & (t < seconds - 0.5)
    y[active] += 0.4 * np.sin(2 * np.pi * 220 * t[active])
    buf = io.BytesIO()
    sf.write(buf, y, sr, format='WAV')
    return {'bytes': buf.getvalue()}


def test_build_prompts(tmp_path):
    source = tmp_path / 'fake.parquet'
    out = tmp_path / 'pool'
    text = 'voici une phrase pour tester la sélection'
    clean = fake_audio()
    rows = [
        (None, 'female', clean), ('None', 'female', clean),
        ('1', 'male', fake_audio(noise=0.001)), ('1', 'male', fake_audio(noise=0.01)),
        ('2', 'male', clean), ('3', 'female', fake_audio(noise=0.008)),
        ('3', 'female', fake_audio(seconds=2)),
    ]
    pq.write_table(pa.Table.from_pylist([
        dict(speaker_id=s, gender=g, normalized_text=text, audio=a) for s, g, a in rows
    ]), source)

    def shards():
        yield source
        raise AssertionError('unexpected shard request')

    def build():
        return prompts.build_language(out, 'fr', shards(), 2, 24000, 42, fetch=shutil.copyfile)

    selected, status = build()
    manifest = out / 'prompts.jsonl'
    original = manifest.read_text(encoding='utf-8')
    records = [json.loads(line) for line in original.splitlines()]
    assert status == 'written' and records == selected
    assert len(records) == 2
    assert {r['speaker'] for r in records} == {'1', '3'}
    for r in records:
        assert set(r) == {'lang', 'speaker', 'gender', 'wav', 'text', 'dur', 'snr'}
        assert r['lang'] == 'fr' and r['text'] == text
        assert r['wav'] == f"fr/fr_{r['speaker']}.wav"
        y, sr = sf.read(out / r['wav'])
        assert sr == 24000 and 3 <= r['dur'] == len(y) / sr <= 10
        assert abs(r['dur'] - 5.3) < 0.03
        assert abs(np.abs(y).max() - 0.9) < 0.001
        assert r['snr'] >= 15
    source.unlink()
    assert build() == (records, 'skipped')
    assert manifest.read_text(encoding='utf-8') == original
