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
