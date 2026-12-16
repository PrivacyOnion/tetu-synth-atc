import os
import sys

import numpy as np
import pytest

pytest.importorskip('torch')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'asr'))
import train_nemotron as T  # noqa: E402


def _tone(f0=120.0, sec=1.0):
    t = np.arange(int(T.SR * sec)) / T.SR
    return (0.3 * np.sign(np.sin(2 * np.pi * f0 * t)) * np.hanning(len(t))).astype(np.float32)


def test_voice_perturb_off_is_identity():
    y = _tone()
    assert T.voice_perturb(y, np.random.default_rng(0), 0.0) is y


def test_voice_perturb_keeps_length_and_range():
    pytest.importorskip('parselmouth')
    y = _tone()
    out = T.voice_perturb(y, np.random.default_rng(1), 1.0)
    assert out.shape == y.shape and out.dtype == np.float32
    assert np.max(np.abs(out)) <= 1.0 and not np.allclose(out, y)
