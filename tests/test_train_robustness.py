import os
import sys
import time

import pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'asr'))
import lm_decode as L  # noqa: E402
import train_nemotron as T  # noqa: E402


def test_prune_evals_keeps_most_recent_and_best(tmp_path):
    for d in ['step300', 'step600', 'step900', 'step1200', 'step1500', 'best', 'last', 'stepx']:
        (tmp_path / d).mkdir()
    (tmp_path / 'step1800').write_text('a file, not a checkpoint dir')
    gone = T.prune_evals(str(tmp_path), 2)
    assert sorted(gone) == ['step300', 'step600', 'step900']
    left = sorted(p.name for p in tmp_path.iterdir())
    assert left == ['best', 'last', 'step1200', 'step1500', 'step1800', 'stepx']


def test_prune_evals_zero_keeps_all(tmp_path):
    (tmp_path / 'step300').mkdir()
    assert T.prune_evals(str(tmp_path), 0) == []
    assert (tmp_path / 'step300').is_dir()


def test_oom_split_halves_and_keeps_order():
    calls = []

    def fn(items):
        calls.append(len(items))
        if len(items) > 2:
            raise torch.OutOfMemoryError('fake')
        return [x * 10 for x in items]
    assert L.oom_split(fn, list(range(7))) == [x * 10 for x in range(7)]
    assert calls[0] == 7 and max(calls[1:]) <= 4


def test_oom_split_single_item_gives_up():
    def fn(items):
        raise torch.OutOfMemoryError('fake')
    with pytest.raises(torch.OutOfMemoryError):
        L.oom_split(fn, [1], retries=1, wait=0.0)


class _Hang(torch.utils.data.IterableDataset):
    """Yields forever, except that the first worker generation hangs in a busy loop after one item."""
    def __init__(self, flag):
        self.flag = flag

    def __iter__(self):
        yield 0
        if not os.path.exists(self.flag):
            open(self.flag, 'w').close()
            while True:
                pass
        while True:
            yield 1


@pytest.mark.skipif(not hasattr(os, 'fork'), reason='needs fork')
def test_stalled_loader_times_out_and_restarts(tmp_path):
    ds = _Hang(str(tmp_path / 'hung'))

    def make():
        return torch.utils.data.DataLoader(ds, batch_size=None, num_workers=1, persistent_workers=True, timeout=1.0)
    dl = make()
    it = iter(dl)
    assert next(it) == 0
    t = time.monotonic()
    with pytest.raises(RuntimeError, match='timed out'):
        next(it)
    assert time.monotonic() - t < 10
    T.stop_loader(dl)
    dl = make()
    it = iter(dl)
    assert next(it) == 0 and next(it) == 1      # fresh workers, second generation does not hang
    T.stop_loader(dl)


def _clip(sec=2.0, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    t = np.arange(int(T.SR * sec)) / T.SR
    return (0.2 * np.sin(2 * np.pi * 180 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
            + 0.01 * rng.standard_normal(len(t))).astype(np.float32)


def test_radio_artifacts_off_and_short_are_identity():
    import numpy as np
    y = _clip()
    assert T.radio_artifacts(y, np.random.default_rng(0), 0.0) is y
    s = _clip(0.1)
    assert T.radio_artifacts(s, np.random.default_rng(0), 1.0) is s


def test_radio_artifacts_keeps_length_range_and_changes():
    import numpy as np
    y, other = _clip(), _clip(1.0, seed=1)
    changed = 0
    for s in range(30):
        out = T.radio_artifacts(y, np.random.default_rng(s), 1.0, other)
        assert out.shape == y.shape and out.dtype == np.float32
        assert np.all(np.isfinite(out)) and np.max(np.abs(out)) <= 1.0
        changed += not np.allclose(out, y)
    assert changed >= 20


def test_radio_artifacts_deterministic():
    import numpy as np
    y = _clip()
    a = T.radio_artifacts(y, np.random.default_rng(3), 1.0, _clip(0.5))
    b = T.radio_artifacts(y, np.random.default_rng(3), 1.0, _clip(0.5))
    assert np.array_equal(a, b)


def test_load_dev_pooled_dedupes(monkeypatch):
    fake = {11: [{'id': 'a'}, {'id': 'b'}], 12: [{'id': 'b'}, {'id': 'c'}]}
    monkeypatch.setattr(T, 'load_dev_uwb_train', lambda n, seed=11: fake[seed])
    assert [it['id'] for it in T.load_dev_pooled(800, '11,12')] == ['a', 'b', 'c']
    assert [it['id'] for it in T.load_dev_pooled(800, '12')] == ['b', 'c']


def test_muon_accepts_per_layer_groups():
    if not hasattr(torch.optim, 'Muon'):
        pytest.skip('torch without Muon')
    w1, w2 = torch.nn.Parameter(torch.randn(64, 64)), torch.nn.Parameter(torch.randn(64, 64))
    opt = torch.optim.Muon([dict(params=[w1], lr=0.02 * 0.5, weight_decay=0.0), dict(params=[w2], lr=0.02, weight_decay=0.0)],
                           lr=0.02, momentum=0.95, nesterov=True, adjust_lr_fn='match_rms_adamw')
    a1, a2 = w1.detach().clone(), w2.detach().clone()
    (w1.sum() + w2.sum()).backward()
    opt.step()
    d1, d2 = (w1 - a1).norm().item(), (w2 - a2).norm().item()
    assert 0 < d1 < d2 and abs(d2 / d1 - 2.0) < 0.05     # the half-lr group moves half as far
