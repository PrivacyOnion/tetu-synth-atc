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


def test_run_guarded_returns_result():
    out = T.run_guarded(lambda: np.arange(5.0), timeout=10)
    assert np.array_equal(out, np.arange(5.0))


@pytest.mark.skipif(not hasattr(os, 'fork'), reason='needs fork')
def test_run_guarded_kills_hung_call():
    import time

    def spin():
        while True:
            pass
    t = time.monotonic()
    assert T.run_guarded(spin, timeout=0.5) is None
    assert time.monotonic() - t < 5


@pytest.mark.skipif(not hasattr(os, 'fork'), reason='needs fork')
def test_run_guarded_failure_is_none():
    def boom():
        raise RuntimeError('x')
    assert T.run_guarded(boom, timeout=5) is None


@pytest.mark.skipif(not hasattr(os, 'fork'), reason='needs fork')
def test_run_guarded_large_output():
    out = T.run_guarded(lambda: np.ones(16000 * 30), timeout=10)   # bigger than a pipe buffer
    assert out.shape == (16000 * 30,) and out.sum() == 16000 * 30
