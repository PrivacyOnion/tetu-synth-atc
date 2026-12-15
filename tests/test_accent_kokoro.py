"""Offline tests using a subset of hexgrad/Kokoro-82M config.json's vocab."""
import random
from types import SimpleNamespace

import pytest

from asr import kokoro_synth as synth
from tsa import atc_text, voices
from tsa.accent_kokoro import COUNTRY_L1, accent, from_ipa, to_ipa


VOCAB = frozenset(' ,.!?AIOQTWYabdefhijklmnoprstuvwxzðŋɑɒɔæəɛɜɡɪɹɾʁʃʊʌʒʤʧˈˌːθᵊᵻœʈɖʔ')


@pytest.mark.parametrize('l1,strength', [('cs', 0), ('en', 1), ('en-US', 1), (None, 1), ('unknown', 1)])
def test_bypass_is_exact(l1, strength):
    ps = '  wˈʌn θɹˈi ❓ '
    rng = random.Random(1)
    state = rng.getstate()
    assert accent(ps, l1, strength, rng, VOCAB) == ps
    assert rng.getstate() == state


# Plausible hand-written Misaki strings, not output captured from a running G2P.
@pytest.mark.parametrize('ps', [
    'klˈIm flˈIt lˈɛvᵊl θɹˈi tˈu zˈiɹO.',
    'kˈɑntækt pɹˈɑhə ɹˈAdˌɑɹ.',
    'skwˈɔk sˈɛvᵊn θˈWzənd.',
    'ʧˈɑːli ʤˈYn, ɡˈQ.',
    'ɹˈɑʤəɹ bˈʌTəɹ bˈʌɾəɹ bˈɑksᵻz.',
])
def test_round_trip(ps):
    assert from_ipa(to_ipa(ps), VOCAB) == ps


def test_phone_expansion_and_inventory_fallback():
    assert to_ipa('A I O Q W Y ʧ ʤ ɹ əɹ') == 'eɪ aɪ oʊ əʊ aʊ ɔɪ tʃ dʒ ɹ ɚ'
    assert from_ipa('r x ɦ ʁ', VOCAB) == 'r x h ʁ'
    assert from_ipa('r x ɦ ʁ ❓', set('ɾɹh ')) == 'ɾ h h ɹ '
    assert from_ipa('tʃ eɪ', set('tʃ eɪ')) == 'tʃ eɪ'


def test_czech_transfer():
    ps = accent('wˈɪnd θɹˈi', 'cs', 1, random.Random(1), VOCAB)
    assert ps.startswith('v') and ps.split()[1][0] in 'tsf'
    assert 'r' in ps and 'ɹ' not in ps
    assert set(ps) <= VOCAB
    assert accent('T ɾ', 'cs', 1, random.Random(1), VOCAB) == 't t'


def test_country_coverage_and_voice_preference():
    countries = {s['country'] for s in atc_text.SCENARIOS} | {h for _, h, _ in atc_text.AIRLINES}
    assert countries <= COUNTRY_L1.keys()
    assert set(COUNTRY_L1.values()) <= set(voices.ACCENTS_EN) | {None}
    assert COUNTRY_L1['ua'] == 'uk' and COUNTRY_L1['uk'] is None
    rng = random.Random(4)
    meta = dict(role='pilot', cs_home='de', scenario='LKAA')
    bounds = synth.strength_range('0.7,0.7')
    assert synth.pick_accent(meta, 'af_heart', rng, 1, bounds) == ('de', 0.7)
    meta['role'] = 'atco'
    assert synth.pick_accent(meta, 'zf_xiaobei', rng, 1, bounds) == ('cs', 0.7)
    assert synth.pick_accent(meta, 'ff_siwis', rng, 1, bounds) == ('fr', 0.7)
    assert synth.pick_accent(meta, 'ff_siwis', rng, 0, bounds) == (None, 0.0)


def test_default_uses_text_pipeline():
    def pipe(text, **kwargs):
        yield text, kwargs

    results = synth.synthesize(pipe, 'Three.', 'blend', 1.2, None, 0, random.Random(1))
    assert list(results) == [('Three.', dict(voice='blend', speed=1.2, split_pattern=None))]


def test_accented_pipeline_splits_after_expansion():
    # Italian epenthesis grows this already full chunk beyond the model limit.
    ps = 'k ' * 254 + 'kt'
    assert len(ps) == 510

    def generate(phones, *, voice, speed):
        assert 0 < len(phones) <= 510 and set(phones) <= VOCAB
        assert (voice, speed) == ('blend', 1.2)
        yield phones

    pipe = SimpleNamespace(model=SimpleNamespace(vocab=VOCAB), g2p=lambda text: ('', [text]),
                           en_tokenize=lambda tokens: [(tokens[0], ps, tokens)], generate_from_tokens=generate)
    results = list(synth.synthesize(pipe, 'Test.', 'blend', 1.2, 'it', 1, random.Random(1)))
    assert len(results) == 2
    assert ' '.join(results) == accent(ps, 'it', 1, random.Random(1), VOCAB)
