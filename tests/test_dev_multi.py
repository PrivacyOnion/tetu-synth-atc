"""Multi-radio dev set: every radio weighs the same, whatever its number of clips (asr/train_nemotron.py)."""
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in (_ROOT, os.path.join(_ROOT, 'tsa'), os.path.join(_ROOT, 'asr')):
    sys.path.insert(0, _d)
pytest.importorskip('torch')
import train_nemotron as T


def test_macro_wer_weighs_radios_equally():
    items = [{'id': str(i), 'ref': 'descend flight level', 'src': 'uwb'} for i in range(9)] + \
            [{'id': 'x', 'ref': 'turn left heading', 'src': 'atcosim'}]
    m, per = T.macro_wer(items, ['descend flight level'] * 9 + ['turn right heading'])
    assert per['uwb'] == 0 and per['atcosim'] == pytest.approx(33.33, abs=0.1)
    assert m == pytest.approx(16.67, abs=0.1)                      # pooled WER would be 3.3


def test_items_without_source_are_one_radio():
    items = [{'id': 'a', 'ref': 'one two'}, {'id': 'b', 'ref': 'three four'}]
    m, per = T.macro_wer(items, ['one two', 'three five'])
    assert list(per) == ['uwb'] and m == pytest.approx(25, abs=0.1)


def test_load_dev_multi_tags_sources(monkeypatch):
    monkeypatch.setattr(T, 'load_dev_pooled', lambda n, seeds: [{'id': 'u', 'audio': np.zeros(8), 'ref': 'a'}])
    monkeypatch.setattr(T, 'load_dev_atcosim', lambda n: [{'id': 's', 'audio': np.zeros(8), 'ref': 'b', 'src': 'atcosim'}])
    assert [(i['id'], i['src']) for i in T.load_dev_multi(5, '11', 5)] == [('u', 'uwb'), ('s', 'atcosim')]
    assert [i['id'] for i in T.load_dev_multi(0, '11', 5)] == ['s']
    assert T.load_dev_multi(0, '11', 0) == []


def test_load_dev_tartan(monkeypatch):
    import tartan_corpus
    rows = [dict(id=f't{i}', audio=np.zeros(n), text=t) for i, (n, t) in enumerate([(16000, 'cleared to land'), (16000, ''), (800, 'roger'), (16000, 'roger')])]
    monkeypatch.setattr(tartan_corpus, 'load_reviewed', lambda: rows)
    assert [(i['id'], i['src']) for i in T.load_dev_multi(0, '11', 0, 10)] == [('t0', 'tartan'), ('t3', 'tartan')]
    assert len(T.load_dev_tartan(1)) == 1
