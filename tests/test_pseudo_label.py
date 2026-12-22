"""Filters of asr/pseudo_label.py: which machine labels of real audio may enter training."""
import json
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in (_ROOT, os.path.join(_ROOT, 'tsa'), os.path.join(_ROOT, 'asr')):
    sys.path.insert(0, _d)
import pseudo_label as P

GOOD = dict(text='united one five one descend and maintain flight level three three zero', loop=False, wer_b=0.05, wer_c=0.1, wps=3.0)


def test_usable():
    assert P.usable(GOOD, 0.2, 0.3)
    for bad in (dict(text=''), dict(loop=True), dict(wer_b=0.3), dict(wer_c=0.4), dict(wps=9.0), dict(wps=0.2)):
        assert not P.usable(dict(GOOD, **bad), 0.2, 0.3), bad


@pytest.mark.parametrize('text', ['i certify that the following is a true re recording of the original', 'end of the rerecording concerning events',
                                  'we have a hijacked aircraft', 'the pilot is unconscious', 'november four seven bravo alpha memphis center'])
def test_certificates_and_accidents_are_dropped(text):
    assert not P.usable(dict(GOOD, text=text), 0.2, 0.3)


def test_looped():
    assert P.looped('excuse me excuse me excuse me') and not P.looped('two two two climb')


def test_manifest_paths_are_relative_to_the_manifest(tmp_path):
    (tmp_path / 'm.jsonl').write_text(json.dumps(dict(audio_filepath='audio/a.flac', duration=2.0)) + '\n' + json.dumps(dict(audio_filepath='audio/b.flac', duration=0.2)) + '\n')
    it = P.load_manifest_pool(str(tmp_path / 'm.jsonl'))
    assert [os.path.normpath(i['audio_filepath']) for i in it] == [os.path.normpath(str(tmp_path / 'audio' / 'a.flac'))] and it[0]['id'] == 'a'
