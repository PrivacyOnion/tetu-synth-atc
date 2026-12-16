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


def _speechlike(sec=2.0, seed=0):
    rng = np.random.default_rng(seed)
    y = _tone(140.0, sec) + 0.01 * rng.standard_normal(int(T.SR * sec)).astype(np.float32)
    return y.astype(np.float32)


def test_voice_quality_off_is_identity():
    y = _speechlike()
    assert T.voice_quality(y, np.random.default_rng(0), 0.0) is y


def test_voice_quality_keeps_length_range_and_changes():
    y = _speechlike()
    changed = 0
    for s in range(20):
        out = T.voice_quality(y, np.random.default_rng(s), 1.0)
        assert out.shape == y.shape and out.dtype == np.float32
        assert np.all(np.isfinite(out)) and np.max(np.abs(out)) <= 1.0
        changed += not np.allclose(out, y)
    assert changed >= 15          # with three independent parts, nearly every draw changes something


def test_voice_quality_short_clip_untouched():
    y = _speechlike(0.1)
    assert T.voice_quality(y, np.random.default_rng(0), 1.0) is y


def test_voice_quality_deterministic():
    y = _speechlike()
    a = T.voice_quality(y, np.random.default_rng(7), 1.0)
    b = T.voice_quality(y, np.random.default_rng(7), 1.0)
    assert np.array_equal(a, b)


def test_band_noise_is_band_limited():
    x = T._band_noise(16000, np.random.default_rng(0), 300.0, 3800.0)
    spec = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(16000, 1.0 / T.SR)
    assert abs(x.std() - 1.0) < 1e-6
    assert spec[(f < 300) | (f > 3800)].sum() < 1e-9 * spec.sum()


def test_voice_params_ranges_and_correlation():
    rng = np.random.default_rng(0)
    ind = np.array([T.voice_params(rng, 0.0) for _ in range(3000)])
    cor = np.array([T.voice_params(rng, 1.0) for _ in range(3000)])
    for P in (ind, cor):
        assert P[:, 0].min() >= 0.84 and P[:, 0].max() <= 1.2
        assert P[:, 1].min() >= 85.0 and P[:, 1].max() <= 270.0
        assert P[:, 2].min() >= 0.6 and P[:, 2].max() <= 1.6
    c_ind = np.corrcoef(np.log(ind[:, 0]), np.log(ind[:, 1]))[0, 1]
    c_cor = np.corrcoef(np.log(cor[:, 0]), np.log(cor[:, 1]))[0, 1]
    assert abs(c_ind) < 0.1 and c_cor > 0.5
