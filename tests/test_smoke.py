"""Fast smoke tests for Tetu Synth ATC (TSA) — runs offline without model weights.

usage: python3 tests/test_smoke.py
"""
import os
import sys
import py_compile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TSA_DIR = os.path.join(ROOT, 'tsa')
sys.path.insert(0, TSA_DIR)


def test_syntax_all():
    checked = 0
    for sub in ('tsa', 'scripts', 'tests'):
        base = os.path.join(ROOT, sub)
        for fn in sorted(os.listdir(base)):
            if fn.endswith('.py'):
                py_compile.compile(os.path.join(base, fn), doraise=True)
                checked += 1
    assert checked >= 20, f'expected >=20 python files, got {checked}'


def test_paths():
    import paths as P
    assert os.path.isdir(P.ROOT)
    assert os.path.isfile(P.SPEAKERS_FILE)
    assert os.path.isfile(P.VOX_REFS2_CSV)
    assert os.path.isfile(P.MODEL_LIST)


def test_phraseology():
    import atc_text as T
    import fr_gen as F

    g = T.Gen(42)
    text, segs, meta = T.sample(g)
    assert text and segs and meta['lang'] in ('en', 'fr')

    s = F.sample(42)
    assert s['text'] and s['tts'] and s['lang'] == 'fr'
    assert s['text'] == s['text'].lower()


def test_radio4_channel():
    import numpy as np
    import radio4 as R4

    rng = np.random.default_rng(123)
    speech = 0.1 * rng.standard_normal(16000 * 2).astype(np.float32)
    for style in ('atco2', 'uwb'):
        z, info = R4.Channel(style=style)(speech, np.random.default_rng(7), role='pilot')
        assert z.dtype == np.float32
        assert len(z) >= len(speech)
        assert np.isfinite(z).all()
        assert info['style'] == style


if __name__ == '__main__':
    test_syntax_all()
    test_paths()
    test_phraseology()
    test_radio4_channel()
    print('TSA smoke tests PASSED')
