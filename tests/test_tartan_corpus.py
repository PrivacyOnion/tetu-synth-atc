"""Selection rules of asr/tartan_corpus.py: no day of the dev clips in training, both airports, whole blocks."""
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, 'asr'))
pd = pytest.importorskip('pandas')
import tartan_corpus as T


@pytest.fixture
def meta():
    rows = []
    for ap in ('kagc', 'kbtp'):
        for day in range(20):
            for i in range(90):
                rows.append(dict(utterance_id=f'{ap}/{day}/{i}', airport=ap, date=f'01-{day:02d}-22', duration_s=4.0 if i else 0.3,
                                 shard=f's{day // 5}', rg=day % 5, review_status='auto'))
    m = pd.DataFrame(rows)
    m.loc[m.utterance_id == 'kagc/3/7', 'review_status'] = 'edited'
    m.loc[m.utterance_id == 'kbtp/9/1', 'review_status'] = 'rejected'
    return m


def test_days_of_the_reviewed_clips_are_held_out(meta):
    assert T.held_out_days(meta) == {('kagc', '01-03-22'), ('kbtp', '01-09-22')}
    s = T.select_shards(meta, 100)
    assert not {('kagc', '01-03-22'), ('kbtp', '01-09-22')} & set(zip(s.airport, s.date, strict=True))
    assert ('kbtp', '01-03-22') in set(zip(s.airport, s.date, strict=True))


def test_hours_and_balance(meta):
    s = T.select_shards(meta, 1.0, balance=0.5)
    h = s.groupby('airport').duration_s.sum() / 3600
    assert all(0.5 <= h[a] < 0.62 for a in ('kagc', 'kbtp'))
    assert s.duration_s.min() >= 1.0


def test_same_seed_same_selection(meta):
    a, b, c = (T.select_shards(meta, 0.5, seed=k).utterance_id.tolist() for k in (1, 1, 2))
    assert a == b and a != c
