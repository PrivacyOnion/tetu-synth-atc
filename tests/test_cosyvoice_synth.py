"""Pure-Python offline tests for asr/cosyvoice_synth.py (no CosyVoice/PyTorch model imports)."""
import json
import os
import random
import sys
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from asr import cosyvoice_synth as synth


def _write_prompts(tmp_path, rows):
    path = tmp_path / 'prompts.jsonl'
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    return tmp_path


class FakeCosyVoice2:
    """Minimal stand-in matching QwenAudio/CosyVoice@06becc8476ae40d1cb9afe8143e7311e650a301c."""

    def __init__(self, *, add_ok=True, chunks=None):
        self.sample_rate = 24000
        self.add_ok = add_ok
        self.chunks = chunks if chunks is not None else [np.full((1, 2400), 0.25, dtype=np.float32)]
        self.added = []
        self.calls = []
        self.frontend = SimpleNamespace(
            text_normalize=lambda text, split=False, text_frontend=True: f'NORM:{text}'
        )

    def add_zero_shot_spk(self, prompt_text, prompt_wav, zero_shot_spk_id):
        self.added.append((prompt_text, prompt_wav, zero_shot_spk_id))
        return self.add_ok

    def inference_cross_lingual(self, tts_text, prompt_wav, zero_shot_spk_id='', stream=False, speed=1.0, text_frontend=True):
        self.calls.append(('cross_lingual', tts_text, prompt_wav, zero_shot_spk_id, stream, speed, text_frontend))
        for c in self.chunks:
            yield {'tts_speech': c}

    def inference_zero_shot(
        self, tts_text, prompt_text, prompt_wav, zero_shot_spk_id='', stream=False, speed=1.0, text_frontend=True
    ):
        self.calls.append(('zero_shot', tts_text, prompt_text, prompt_wav, zero_shot_spk_id, stream, speed, text_frontend))
        for c in self.chunks:
            yield {'tts_speech': c}


def test_import_has_no_cosyvoice_dependency():
    assert 'cosyvoice' not in sys.modules
    assert synth.COSYVOICE_COMMIT == '06becc8476ae40d1cb9afe8143e7311e650a301c'


def test_load_pools_resolves_paths_and_groups_by_lang(tmp_path):
    abs_wav = os.path.abspath(str(tmp_path / 'already_abs.wav'))
    rows = [
        {'lang': 'cs', 'speaker': '101', 'gender': 'male', 'wav': 'cs/cs_101.wav', 'text': 'dobry den', 'dur': 5.4},
        {'lang': 'cs', 'speaker': '102', 'gender': 'female', 'wav': 'cs/cs_102.wav', 'text': 'ahoj', 'dur': 6.1},
        {'lang': 'en_accented', 'speaker': '201', 'gender': 'male', 'wav': abs_wav, 'text': 'we agree on this', 'dur': 5.8},
    ]
    manifest = tmp_path / 'prompts.jsonl'
    manifest.write_text('\n' + '\n'.join(json.dumps(r) for r in rows) + '\n\n', encoding='utf-8')

    pools = synth.load_pools(str(tmp_path))
    assert set(pools) == {'cs', 'en_accented'}
    assert len(pools['cs']) == 2
    assert pools['cs'][0]['wav'] == os.path.join(str(tmp_path), 'cs/cs_101.wav')
    assert pools['en_accented'][0]['wav'] == abs_wav


def test_prompt_mode_and_weighted_sampling(tmp_path):
    rows = [
        {'lang': 'cs', 'speaker': 'c1', 'gender': 'male', 'wav': 'cs/c1.wav', 'text': 'cesky text', 'dur': 6.0},
        {'lang': 'sk', 'speaker': 's1', 'gender': 'female', 'wav': 'sk/s1.wav', 'text': 'slovensky text', 'dur': 6.0},
        {'lang': 'nl', 'speaker': 'n1', 'gender': 'male', 'wav': 'nl/n1.wav', 'text': 'nederlands', 'dur': 6.0},
        {'lang': 'en_accented', 'speaker': 'e1', 'gender': 'female', 'wav': 'en_accented/e1.wav',
         'text': 'european parliament speech', 'dur': 5.5},
        {'lang': 'xx_unknown', 'speaker': 'u1', 'gender': 'male', 'wav': 'xx/u1.wav', 'text': 'ignored', 'dur': 5.0},
    ]
    pools = synth.load_pools(str(_write_prompts(tmp_path, rows)))

    # Central Europe weights come first in POOL_W.
    assert synth.POOL_W['cs'] > synth.POOL_W['sk'] > synth.POOL_W['nl']

    counts = Counter()
    modes = {}
    rng = random.Random(123)
    for _ in range(2500):
        lang, prompt, mode = synth.pick_prompt(rng, pools)
        counts[lang] += 1
        modes[lang] = mode
        assert prompt['lang'] == lang

    assert 'xx_unknown' not in counts
    assert counts['cs'] > counts['sk'] > counts['nl']
    assert modes == {'cs': 'cross_lingual', 'sk': 'cross_lingual', 'nl': 'cross_lingual', 'en_accented': 'zero_shot'}

    # Missing/blank transcript on en_accented falls back safely to cross_lingual.
    assert synth.prompt_mode({'lang': 'en_accented', 'text': '   '}) == 'cross_lingual'
    assert synth.prompt_mode({'lang': 'de', 'text': 'guten tag'}) == 'cross_lingual'

    with pytest.raises(ValueError):
        synth.pick_prompt(random.Random(1), {'xx_unknown': rows[-1:]})


def test_synthesize_caches_speaker_features_and_routes_apis():
    model = FakeCosyVoice2(chunks=[np.ones((1, 1200), np.float32) * 0.2, np.ones((1, 800), np.float32) * -0.4])
    cached = set()

    cs_prompt = {'lang': 'cs', 'speaker': '42', 'wav': '/prompts/cs/cs_42.wav', 'text': 'dnes budeme hlasovat'}
    en_prompt = {'lang': 'en_accented', 'speaker': '77', 'wav': '/prompts/en_accented/en_77.wav',
                 'text': 'thank you mister president'}

    # First cross-lingual call caches once with empty prompt_text; second reuses cache.
    y1 = synth.synthesize(model, 'Praha radar, C S A four one two.', cs_prompt, 'cross_lingual', 1.32, cached)
    y2 = synth.synthesize(model, 'Climb flight level three two zero.', cs_prompt, 'cross_lingual', 1.28, cached)
    assert y1.shape == (2000,) and y1.dtype == np.float32
    assert y2.shape == (2000,)
    assert model.added == [('', '/prompts/cs/cs_42.wav', 'cross_lingual:cs:42')]
    assert model.calls == [
        ('cross_lingual', 'Praha radar, C S A four one two.', '', 'cross_lingual:cs:42', False, 1.32, False),
        ('cross_lingual', 'Climb flight level three two zero.', '', 'cross_lingual:cs:42', False, 1.28, False),
    ]

    # Zero-shot en_accented caches once WITH prompt transcript and calls inference_zero_shot.
    synth.synthesize(model, 'Roger, Q N H one zero one three.', en_prompt, 'zero_shot', 1.25, cached, text_frontend=True)
    synth.synthesize(model, 'Cleared to land runway two four.', en_prompt, 'zero_shot', 1.30, cached, text_frontend=True)
    assert len(model.added) == 2
    assert model.added[1] == ('NORM:thank you mister president', '/prompts/en_accented/en_77.wav', 'zero_shot:en_accented:77')
    assert model.calls[2:] == [
        ('zero_shot', 'Roger, Q N H one zero one three.', '', '', 'zero_shot:en_accented:77', False, 1.25, True),
        ('zero_shot', 'Cleared to land runway two four.', '', '', 'zero_shot:en_accented:77', False, 1.30, True),
    ]


def test_cache_failure_raises_without_poisoning_cache():
    model = FakeCosyVoice2(add_ok=False)
    cached = set()
    prompt = {'lang': 'pl', 'speaker': '9', 'wav': '/p/pl_9.wav', 'text': 'dzien dobry'}
    with pytest.raises(RuntimeError):
        synth.ensure_speaker_cached(model, prompt, 'cross_lingual', cached)
    assert cached == set()


def test_sample_speed_is_fast_skewed_and_bounded():
    rng_a, rng_p = random.Random(7), random.Random(7)
    atco = [synth.sample_speed(rng_a, 'atco', speed_shift=0.15) for _ in range(1000)]
    pilot = [synth.sample_speed(rng_p, 'pilot', speed_shift=0.15) for _ in range(1000)]

    assert min(atco) >= 1.15 and max(atco) <= 1.45
    assert min(pilot) >= 1.10 and max(pilot) <= 1.40
    assert np.mean(atco) > np.mean(pilot) > 1.22
    # Extreme shifts stay within safe mel-interpolation clamps.
    assert synth.sample_speed(random.Random(1), 'pilot', speed_shift=-5.0) == 0.65
    assert synth.sample_speed(random.Random(1), 'atco', speed_shift=5.0) == 1.55


def test_postprocess_audio_trims_normalises_and_filters():
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    tone = 0.2 * np.sin(2 * np.pi * 300 * t)
    padded = np.concatenate([np.zeros(sr // 2, np.float32), tone, np.zeros(sr // 2, np.float32)])

    y = synth.postprocess_audio(padded, sr_in=sr, sr_out=sr)
    assert y is not None and y.dtype == np.float32
    assert abs(float(np.abs(y).max()) - 0.9) < 1e-4
    assert len(y) < len(padded) and len(y) >= sr

    # Resample hook is used when sample rates differ.
    called = []

    def fake_resample(arr, src, dst):
        called.append((src, dst))
        return padded

    y2 = synth.postprocess_audio(tone, sr_in=24000, sr_out=16000, resample_fn=fake_resample)
    assert called == [(24000, 16000)] and y2 is not None

    # Rejects empty, silent, NaN, too short, and too long clips.
    assert synth.postprocess_audio(np.empty(0, np.float32), sr, sr) is None
    assert synth.postprocess_audio(np.zeros(sr, np.float32), sr, sr) is None
    bad = tone.copy()
    bad[10] = np.nan
    assert synth.postprocess_audio(bad, sr, sr) is None
    assert synth.postprocess_audio(tone[:4000], sr, sr) is None
    long_tone = np.tile(tone, 26)
    assert synth.postprocess_audio(long_tone, sr, sr) is None


def test_build_manifest_row_and_resume(tmp_path):
    fn = str(tmp_path / 'audio' / 'cosy11_0000001.flac')
    row = synth.build_manifest_row(
        audio_filepath=fn,
        duration=2.34567,
        text='praha radar csa four one two climb flight level three two zero',
        tts='Praha radar, C S A four one two, climb flight level three two zero.',
        role='atco',
        scenario='LKAA',
        uid='cosy11_0000001',
        prompt_lang='cs',
        prompt_speaker='1042',
        prompt_gender='male',
        mode='cross_lingual',
        speed=1.3126,
        qc_wer=0.083,
    )
    # Round-trips through JSON and matches TSA/Nemotron manifest schema.
    parsed = json.loads(json.dumps(row))
    assert parsed == {
        'audio_filepath': fn,
        'clean': fn,
        'always_fly': True,
        'duration': 2.346,
        'text': 'praha radar csa four one two climb flight level three two zero',
        'tts': 'Praha radar, C S A four one two, climb flight level three two zero.',
        'target_lang': 'en-US',
        'lang': 'en',
        'role': 'atco',
        'scenario': 'LKAA',
        'voice': 'cosyvoice:cross_lingual:cs:1042',
        'prompt_lang': 'cs',
        'prompt_speaker': '1042',
        'prompt_gender': 'male',
        'mode': 'cross_lingual',
        'speed': 1.313,
        'accent': 'cs',
        'uid': 'cosy11_0000001',
        'engine': 'cosyvoice',
        'qc_wer': 0.083,
    }

    # Omitting prompt_gender omits the optional field cleanly.
    row_no_gender = synth.build_manifest_row(
        audio_filepath=fn, duration=1.0, text='roger', tts='Roger.', role='pilot', scenario='LKPR',
        uid='cosy11_0000002', prompt_lang='en_accented', prompt_speaker='5', mode='zero_shot', speed=1.2,
    )
    assert 'prompt_gender' not in row_no_gender and row_no_gender['qc_wer'] is None

    # Resume ignores blank lines and a truncated trailing line.
    man = tmp_path / 'manifest.11.jsonl'
    assert synth.load_done_uids(str(man)) == set()
    man.write_text(json.dumps(parsed) + '\n\n{"uid": "cosy11_0000002"}\n{"uid": "trunc', encoding='utf-8')
    assert synth.load_done_uids(str(man)) == {'cosy11_0000001', 'cosy11_0000002'}


def test_cli_parse_and_path_helpers(tmp_path, monkeypatch):
    args = synth.parse_args(['--out', str(tmp_path / 'out'), '--prompts', str(tmp_path / 'p'), '--num', '50'])
    assert args.prefix == 'cosy' and args.fp16 is True and args.text_frontend is False
    assert args.qc_model == 'nvidia/nemotron-3.5-asr-streaming-0.6b'

    args_off = synth.parse_args([
        '--out', str(tmp_path / 'out'), '--prompts', str(tmp_path / 'p'),
        '--no-fp16', '--text-frontend', '--qc-model', '',
    ])
    assert args_off.fp16 is False and args_off.text_frontend is True and args_off.qc_model == ''

    with pytest.raises(SystemExit):
        synth.parse_args(['--out', str(tmp_path / 'out'), '--prompts', str(tmp_path / 'p'), '--num', '-1'])
    with pytest.raises(SystemExit):
        synth.parse_args(['--out', str(tmp_path / 'out'), '--prompts', str(tmp_path / 'p'), '--qc-batch', '0'])

    fake_repo = tmp_path / 'CosyVoice'
    fake_matcha = fake_repo / 'third_party' / 'Matcha-TTS'
    fake_model = fake_repo / 'pretrained_models' / 'CosyVoice2-0.5B'
    fake_matcha.mkdir(parents=True)
    fake_model.mkdir(parents=True)

    monkeypatch.setattr(sys, 'path', list(sys.path))
    synth.add_cosyvoice_paths(str(fake_repo))
    assert str(fake_repo) in sys.path and str(fake_matcha) in sys.path
    assert synth.resolve_model_dir('', str(fake_repo)) == str(fake_model)


def test_atc_text_sampling_to_manifest_row(tmp_path):
    from tsa import atc_text as T

    rows = [
        {'lang': 'cs', 'speaker': '55', 'gender': 'male', 'wav': 'cs/cs_55.wav', 'text': 'cesky projev', 'dur': 5.8},
        {'lang': 'en_accented', 'speaker': '88', 'gender': 'female', 'wav': 'en_accented/en_88.wav',
         'text': 'good morning colleagues', 'dur': 5.2},
    ]
    pools = synth.load_pools(str(_write_prompts(tmp_path, rows)))
    tone = 0.25 * np.sin(2 * np.pi * 240 * np.arange(16000, dtype=np.float32) / 16000)[None, :]
    model = FakeCosyVoice2(chunks=[tone])
    cached = set()

    generated = []
    for idx in range(1, 30):
        seed_str = f'cosy-11-{idx}'
        text, segs, meta = T.sample(T.Gen(seed_str))
        if meta['lang'] != 'en' or not text.strip():
            continue
        rng = random.Random(seed_str)
        lang, prompt, mode = synth.pick_prompt(rng, pools)
        speed = synth.sample_speed(rng, meta['role'], 0.15)
        tts = synth.tts_text(segs)
        raw = synth.synthesize(model, tts, prompt, mode, speed, cached)
        y = synth.postprocess_audio(raw, sr_in=16000, sr_out=16000)
        assert y is not None
        row = synth.build_manifest_row(
            audio_filepath=str(tmp_path / f'cosy11_{idx:07d}.flac'),
            duration=len(y) / 16000,
            text=text,
            tts=tts,
            role=meta['role'],
            scenario=meta.get('scenario'),
            uid=f'cosy11_{idx:07d}',
            prompt_lang=lang,
            prompt_speaker=prompt['speaker'],
            prompt_gender=prompt.get('gender'),
            mode=mode,
            speed=speed,
            qc_wer=0.1,
        )
        generated.append(row)
        if len(generated) >= 6:
            break

    assert len(generated) == 6
    assert len(model.added) <= 2   # at most one cache entry per unique prompt
    for row in generated:
        assert row['engine'] == 'cosyvoice' and row['always_fly'] is True
        assert row['prompt_lang'] in {'cs', 'en_accented'}
        assert row['accent'] == row['prompt_lang']
        assert 0.4 <= row['duration'] <= 25.0
        assert not any(c.isdigit() for c in row['tts'])

