import collections
import json
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'asr'))
V = pytest.importorskip('voxcpm_synth')


def test_mode_weights():
    c = collections.Counter(V.pick_mode(random.Random(f's{i}')) for i in range(4000))
    assert c['clone'] == 0 and abs(c['clone_style'] / 4000 - 0.6) < 0.03 and abs(c['design'] / 4000 - 0.4) < 0.03


def test_design_description_grammar_and_fields():
    for i in range(200):
        desc, accent, gender = V.design_description(random.Random(i), 'pilot')
        assert accent in V.ACCENTS and gender in ('man', 'woman')
        assert not desc.startswith('A older') and not desc.startswith('A elder')
        assert f'{accent} accent' in desc


def test_instructed_text():
    tts = 'Lufthansa one two three, climb flight level three four zero.'
    full, acc, _ = V.instructed_text(tts, 'design', random.Random(0), 'pilot')
    assert full.startswith('(') and full.endswith(tts) and acc
    full, acc, _ = V.instructed_text(tts, 'clone_style', random.Random(0), 'atco')
    assert full.startswith('(') and full[1:full.index(')')] in V.STYLES and acc is None
    assert V.instructed_text(tts, 'clone', random.Random(0), 'atco')[0] == tts


def test_dry_run_pipeline(tmp_path):
    pytest.importorskip('soundfile')
    pytest.importorskip('soxr')
    prompts = tmp_path / 'prompts'
    prompts.mkdir()
    import numpy as np
    import soundfile as sf
    sf.write(prompts / 'p.wav', np.zeros(16000, np.float32), 16000)
    (prompts / 'prompts.jsonl').write_text(json.dumps({'lang': 'cs', 'wav': 'p.wav', 'speaker': 's1'}) + '\n')
    out = tmp_path / 'out'
    V.main(['--out', str(out), '--num', '6', '--prompts', str(prompts), '--dry-run', '--qc-batch', '3'])
    rows = [json.loads(l) for l in open(out / 'manifest.1.jsonl')]
    assert all(r['uid'].startswith('dryvox') for r in rows)
    assert len(rows) == 6 and len(list((out / 'audio').iterdir())) == 6
    for r in rows:
        assert r['engine'] == 'voxcpm' and r['always_fly'] and r['clean'] == r['audio_filepath']
        assert 0.5 <= r['duration'] <= 25 and r['text'] and r['accent']
    V.main(['--out', str(out), '--num', '6', '--prompts', str(prompts), '--dry-run'])      # resume: nothing new
    assert len(open(out / 'manifest.1.jsonl').read().splitlines()) == 6
