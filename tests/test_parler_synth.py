"""Description sampling needs only the Python standard library."""
import random

from asr.parler_synth import SPEAKERS, sample_description


def samples(seed, accents=()):
    rng = random.Random(seed)
    return [sample_description(rng, accents) for _ in range(1000)]


def test_seeded_descriptions():
    rows = samples(17)
    assert rows == samples(17)
    assert rows != samples(18)
    assert all(row['accent'] is None and 'accent' not in row['description'] for row in rows)


def test_description_slots():
    rows = samples(42, ('American', 'German'))
    voices = {row['voice'].split(':')[1] for row in rows}
    assert voices == set(SPEAKERS).union(*SPEAKERS.values())
    descriptions = [row['description'] for row in rows]
    for template, values in [('with a {} pitch', ('very low', 'low', 'moderate', 'high')),
                             ('voice is {},', ('monotone', 'slightly expressive', 'expressive and animated')),
                             ('with {} accent', ('an American', 'a German')),
                             ('recording is {} and', ('very clear', 'clear', 'slightly noisy')),
                             ('and {}.', ('very close-sounding', 'close-sounding', 'distant-sounding'))]:
        for value in values:
            assert any(template.format(value) in d for d in descriptions)
    assert all(f"{row['accent']} accent" in row['description'] for row in rows)
    assert any(d.startswith("Jon's voice") for d in descriptions)
    assert any(d.startswith("A female speaker's voice") for d in descriptions)
    assert any(d.startswith("A male speaker's voice") for d in descriptions)


def test_fast_delivery_bias():
    descriptions = [row['description'] for row in samples(11)]
    counts = [sum(f'at a {rate} pace' in d for d in descriptions)
              for rate in ('slightly fast', 'fast', 'very fast')]
    assert sum(counts) == len(descriptions)
    assert 0 < counts[0] < counts[1] < counts[2]
    assert counts[2] > len(descriptions) / 2
