"""URL rule (three addresses read on catalog.archives.gov), facility parsing, exclusions and span merging of asr/faa_corpus.py."""
import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'asr'))
import faa_corpus as F


def test_urls_match_the_catalogue():
    b = 'https://catalog.archives.gov/medialz/dc-metro/rg-237/7419198-9-11-faa/'
    assert F.url(F.MISC, '5 ZNY 354 R56 1230-1429 UTC CO') == b + '5-Miscellaneous/b-Voice-Recordings/5-ZNY-354-R56-1230-1429-UTC-CO.mp3'
    assert F.url(F.N47, '6 ZME 31 R24 1503-1525 UTC, D24 1501-1523 UTC, R25 1508-1525 UTC') == \
        b + '6-N47BA/b-Voice-Recordings/6-ZME-31-R24-1503-1525-UTC%2C-D24-1501-1523-UTC%2C-R25-1508-1525-UTC.mp3'
    assert F.url(F.IAD + 'b-Ground-Control-West/', '1 IAD 27 Ground Control West 1200 - 1342 UTC') == \
        b + '1-AAL-77/b-Voice-Recordings/1-IAD/b-Ground-Control-West/1-IAD-27-Ground-Control-West-1200---1342-UTC.mp3'


def test_facility():
    assert F.facility('5 AWA 395 EWR GC 1230-1330 UTC')[0] == 'EWR'
    assert F.facility('5 AWA 416 ZBW Sec17T AG Ch31 1722-1736 UTC')[0] == 'ZBW'
    assert F.facility('5 AEA 3121 Caldwell ATCT LC 1500-1630 UTC')[0] == 'Caldwell'
    assert F.facility('6 ZKC 46 R48 1522-1550 UTC') == ('ZKC', 'R48 1522-1550 UTC')


def test_list_is_clean():
    titles = [t for _, t in F.FILES]
    assert len(titles) == len(set(titles)) > 100
    assert len({F.facility(t)[0] for t in titles}) >= 20
    assert not [t for t in titles if re.search(r'Phone|EXT|TMU|Sup|R42|R56|DAL1989|UAL|AAL', t)]


def test_merge():
    sr = 100
    assert F.merge([(0, 100), (120, 200), (300, 400)], gap=0.35, max_len=15, sr=sr) == [(0, 200), (300, 400)]
    assert F.merge([(0, 1000), (1010, 1900)], gap=0.35, max_len=15, sr=sr) == [(0, 1000), (1010, 1900)]


def test_cluster_separates_two_voices():
    pytest.importorskip('sklearn')
    r = np.random.default_rng(0)
    a, b = np.eye(8)[0], np.eye(8)[1]
    E = np.stack([v + 0.05 * r.normal(size=8) for v in [a] * 5 + [b] * 5])
    lab = F.cluster(E / np.linalg.norm(E, axis=1, keepdims=True), 0.6)
    assert len(set(lab)) == 2 and len(set(lab[:5])) == 1 and len(set(lab[5:])) == 1
