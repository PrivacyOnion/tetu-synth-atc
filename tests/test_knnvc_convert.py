import argparse
import collections
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'asr'))
K = pytest.importorskip('knnvc_convert')


def _tone(dur=1.2, freq=220.0, sr=16000, amp=0.4, pad_silence=0.15):
    """Generate a harmonic speech-like test signal with leading/trailing silence."""
    t = np.arange(int(dur * sr), dtype=np.float32) / sr
    sig = (
        0.6 * np.sin(2 * np.pi * freq * t)
        + 0.3 * np.sin(2 * np.pi * 2 * freq * t)
        + 0.1 * np.sin(2 * np.pi * 3 * freq * t)
    )
    sig = (amp * sig).astype(np.float32)
    if pad_silence > 0:
        z = np.zeros(int(pad_silence * sr), dtype=np.float32)
        return np.concatenate([z, sig, z])
    return sig


def test_lang_weights_parsing():
    assert K.lang_weights('') == {}
    assert K.lang_weights('cs:3,sk:2,pl:1.5,en_accented:2,fr:0') == {
        'cs': 3.0,
        'sk': 2.0,
        'pl': 1.5,
        'en_accented': 2.0,
        'fr': 0.0,
    }
    for bad in ('cs:-1', 'cs:nan', 'cs:inf', 'badentry', '123:2', 'cs:abc'):
        with pytest.raises(argparse.ArgumentTypeError):
            K.lang_weights(bad)


def test_group_speakers_aggregates_all_wavs(tmp_path):
    sf = pytest.importorskip('soundfile')
    (tmp_path / 'cs').mkdir()
    sf.write(tmp_path / 'cs' / 'a1.wav', _tone(1.0, pad_silence=0.0), 16000)
    sf.write(tmp_path / 'cs' / 'a2.wav', _tone(1.5, pad_silence=0.0), 16000)
    rows = [
        {'lang': 'cs', 'speaker': '101', 'wav': 'cs/a1.wav', 'dur': 12.0, 'gender': 'female'},
        {'lang': 'cs', 'speaker': '101', 'wav': 'cs/a2.wav', 'dur': 11.5},
        {'lang': 'cs', 'speaker': '101', 'wav': 'cs/a2.wav', 'dur': 11.5},  # duplicate
        {'lang': 'sk', 'speaker': '202', 'wav': 'cs/a1.wav'},               # no dur -> probed
    ]
    speakers = K.group_speakers(rows, tmp_path, probe_duration=True)
    by_key = {s.key: s for s in speakers}
    assert set(by_key) == {('cs', '101'), ('sk', '202')}
    assert len(by_key[('cs', '101')].wavs) == 2
    assert by_key[('cs', '101')].total_dur == pytest.approx(23.5, abs=1e-3)
    assert by_key[('cs', '101')].gender == 'female'
    assert by_key[('sk', '202')].total_dur == pytest.approx(1.0, abs=0.02)


def test_target_pool_prefers_long_speakers_and_respects_lang_weights():
    speakers = [
        K.TargetSpeaker('cs', 'long_cs', (Path('a.wav'), Path('b.wav')), total_dur=25.0),
        K.TargetSpeaker('cs', 'short_cs', (Path('c.wav'),), total_dur=5.0),
        K.TargetSpeaker('sk', 'short_sk_1', (Path('d.wav'),), total_dur=12.0),
        K.TargetSpeaker('sk', 'short_sk_2', (Path('e.wav'),), total_dur=3.0),
        K.TargetSpeaker('fr', 'excluded_fr', (Path('f.wav'),), total_dur=40.0),
    ]
    pool = K.TargetPool(speakers, weights={'cs': 3.0, 'sk': 1.0, 'fr': 0.0}, min_speaker_sec=20.0)
    assert 'fr' not in pool.langs
    rng = random.Random(42)
    picks = [pool.pick(rng) for _ in range(4000)]
    lang_counts = collections.Counter(p.lang for p in picks)
    spk_counts = collections.Counter(p.speaker for p in picks)

    # cs:sk = 3:1 -> ~75% / ~25%
    assert abs(lang_counts['cs'] / 4000 - 0.75) < 0.03
    assert abs(lang_counts['sk'] / 4000 - 0.25) < 0.03
    # In cs, >=20s speaker is preferred over 5s speaker.
    assert spk_counts['long_cs'] == lang_counts['cs']
    assert spk_counts['short_cs'] == 0
    # In sk (no speaker >=20s), fallback still works and favours longer speaker.
    assert spk_counts['short_sk_1'] > spk_counts['short_sk_2'] * 2

    with pytest.raises(ValueError):
        K.TargetPool(speakers, weights={'cs': 0.0, 'sk': 0.0, 'fr': 0.0})


def test_lru_cache_eviction_and_exception_safety():
    evicted = []
    cache = K.MatchingSetCache(maxsize=2, on_evict=lambda k, v: evicted.append((k, v)))
    assert cache.get_or_build('a', lambda: 'A') == 'A'
    assert cache.get_or_build('b', lambda: 'B') == 'B'
    # Refresh 'a' so 'b' becomes LRU.
    assert cache.get_or_build('a', lambda: 'SHOULD_NOT_BUILD') == 'A'
    assert cache.hits == 1 and cache.misses == 2
    assert cache.get_or_build('c', lambda: 'C') == 'C'
    assert len(cache) == 2 and 'a' in cache and 'c' in cache and 'b' not in cache
    assert evicted == [('b', 'B')] and cache.evictions == 1

    # Failed build must not corrupt or evict existing entries.
    def boom():
        raise RuntimeError('fail')

    with pytest.raises(RuntimeError):
        cache.get_or_build('d', boom)
    assert len(cache) == 2 and 'a' in cache and 'c' in cache


def test_topk_sampling_and_cli_defaults():
    rng = random.Random(7)
    vals = {K.sample_topk(rng, topk=4, random_topk=True) for _ in range(200)}
    assert vals == set(K.TOPK_CHOICES)
    assert K.sample_topk(rng, topk=6, random_topk=False) == 6

    base = ['--in-manifest', 'm.jsonl', '--prompts', 'p', '--out', 'o']
    a_default = K.parse_args(base)
    assert a_default.topk == 4 and a_default.random_topk is True and a_default.qc_model == ''

    a_fixed = K.parse_args(base + ['--topk', '6'])
    assert a_fixed.topk == 6 and a_fixed.random_topk is False

    a_no_rand = K.parse_args(base + ['--no-random-topk'])
    assert a_no_rand.topk == 4 and a_no_rand.random_topk is False


def test_postprocess_audio_and_spectral_smoothing():
    raw = _tone(1.2, freq=200.0, amp=0.25, pad_silence=0.2)
    y = K.postprocess_audio(raw, sr_in=16000, sr_out=16000)
    assert y is not None
    assert len(y) < len(raw)  # leading/trailing silence trimmed
    assert np.max(np.abs(y)) == pytest.approx(0.9, abs=1e-3)

    # Reject silence, NaN, inf, and too-short clips.
    assert K.postprocess_audio(np.zeros(16000, np.float32)) is None
    bad_nan = raw.copy()
    bad_nan[100] = np.nan
    assert K.postprocess_audio(bad_nan) is None
    assert K.postprocess_audio(_tone(0.2, pad_silence=0.0)) is None

    # Pure-numpy pitch-preserving spectral smoothing keeps length and energy.
    tgt_env = np.ones(257, dtype=np.float32) * 0.5
    conv = K.spectral_smooth_convert(raw, tgt_env, topk=4)
    assert conv.shape == raw.shape and np.isfinite(conv).all()
    assert float(np.abs(conv).max()) > 0.05


def test_source_sampling_filters_and_determinism(tmp_path):
    m1 = tmp_path / 'm1.jsonl'
    m2 = tmp_path / 'm2.jsonl'
    rows1 = [
        {'uid': 'u1', 'engine': 'kokoro', 'clean': 'a1.flac', 'text': 'climb flight level two zero zero'},
        {'uid': 'u2', 'engine': 'piper', 'clean': None, 'audio_filepath': 'radio.flac', 'text': 'descend'},
        {'uid': 'u3', 'engine': 'knnvc', 'clean': 'a3.flac', 'text': 'already converted'},
        {'uid': 'u4', 'engine': 'kokoro+vc', 'clean': 'a4.flac', 'vc_target': 'cs/1', 'text': 'already vc'},
        {'uid': 'u5', 'engine': 'kokoro', 'clean': 'a5.flac', 'text': '   '},
    ]
    rows2 = [
        {'uid': 'u1', 'engine': 'kokoro', 'clean': 'a1.flac', 'text': 'duplicate should be skipped'},
        {'uid': 'u6', 'engine': 'cosyvoice', 'clean': 'a6.flac', 'text': 'roger cleared ils runway two four'},
    ]
    m1.write_text('\n'.join(json.dumps(r) for r in rows1) + '\n{"torn json\n', encoding='utf-8')
    m2.write_text('\n'.join(json.dumps(r) for r in rows2) + '\n', encoding='utf-8')

    items_a = K.sample_sources(f'{m1},{m2}', num=10, seed=11, prefix='knn')
    items_b = K.sample_sources(f'{m2},{m1}', num=10, seed=11, prefix='knn')
    assert [i.src_uid for i in items_a] == [i.src_uid for i in items_b]
    assert {i.src_uid for i in items_a} == {'u1', 'u6'}
    assert all(i.uid.startswith('knn11_') for i in items_a)


def test_build_manifest_row_schema():
    src = {
        'uid': 'khold99_0000000',
        'engine': 'kokoro',
        'text': 'el al eight zero delta readback correct',
        'tts': 'El al eight zero delta, readback correct.',
        'role': 'atco',
        'scenario': 'EGKK',
        'lang': 'en',
        'voice': 'kokoro:bm_fable+zf_xiaoyi:0.84',
        'speed': 1.188,
    }
    item = K.SourceItem(
        uid='knnvc11_deadbeef',
        src=src,
        root=Path('.'),
        clean_path=Path('in.flac'),
        src_uid='khold99_0000000',
        src_engine='kokoro',
    )
    target = K.TargetSpeaker('cs', '124710', (Path('p1.wav'), Path('p2.wav')), total_dur=35.0)
    row = K.build_manifest_row(item, target, topk=3, audio_path=Path('out/audio/knnvc11_deadbeef.flac'), samples=32000)

    assert row['audio_filepath'] == row['clean'] == str(Path('out/audio/knnvc11_deadbeef.flac'))
    assert row['always_fly'] is True
    assert row['duration'] == 2.0
    assert row['text'] == src['text']
    assert row['tts'] == src['tts']
    assert row['role'] == 'atco'
    assert row['scenario'] == 'EGKK'
    assert row['engine'] == 'knnvc'
    assert row['src_uid'] == 'khold99_0000000'
    assert row['src_engine'] == 'kokoro'
    assert row['target_lang'] == 'cs'
    assert row['target_speaker'] == '124710'
    assert row['topk'] == 3
    assert row['accent'] == 'cs'
    assert row['qc_wer'] is None
    assert 'voice' not in row and 'speed' not in row


def test_knnvc_converter_with_stub_model(tmp_path):
    torch = pytest.importorskip('torch')
    sf = pytest.importorskip('soundfile')

    ref1 = tmp_path / 'ref1.wav'
    ref2 = tmp_path / 'ref2.wav'
    sf.write(ref1, _tone(1.0, freq=180.0), 16000)
    sf.write(ref2, _tone(1.2, freq=210.0), 16000)
    speaker = K.TargetSpeaker('cs', 'spk1', (ref1, ref2), total_dur=22.0)

    class StubKNeighborsVC:
        sr = 16000
        hop_length = 320

        def __init__(self):
            self.matching_calls = 0
            self.feature_shapes = []
            self.match_calls = []
            self.vocode_shapes = []

        def get_features(self, x, weights=None, vad_trigger_level=0):
            assert isinstance(x, torch.Tensor) and x.ndim == 2 and x.shape[0] == 1
            assert vad_trigger_level == 0
            self.feature_shapes.append(tuple(x.shape))
            n_frames = max(1, x.shape[1] // self.hop_length)
            return torch.linspace(0.1, 1.0, n_frames * 8, dtype=torch.float32).reshape(n_frames, 8)

        def get_matching_set(self, wavs, weights=None, vad_trigger_level=7):
            self.matching_calls += 1
            assert len(wavs) == 2
            assert all(isinstance(w, torch.Tensor) and w.ndim == 2 and w.shape[0] == 1 for w in wavs)
            assert vad_trigger_level == 0.0
            # Upstream returns CPU tensor.
            return torch.arange(1, 1 + 40 * 8, dtype=torch.float32).reshape(40, 8).cpu()

        def match(self, query_seq, matching_set, synth_set=None, topk=4, tgt_loudness_db=-16, device=None):
            assert tgt_loudness_db is None
            self.match_calls.append((tuple(query_seq.shape), tuple(matching_set.shape), topk))
            return torch.ones(query_seq.shape[0] * self.hop_length, dtype=torch.float32) * 0.3

        def vocode(self, c):
            assert c.ndim == 3
            self.vocode_shapes.append(tuple(c.shape))
            bs, seq_len, _ = c.shape
            t = torch.linspace(0.0, 20.0, seq_len * self.hop_length, dtype=torch.float32)
            return 0.4 * torch.sin(t)[None, :].repeat(bs, 1)

    stub = StubKNeighborsVC()
    conv = K.KnnVCConverter(stub, device='cpu', cache_size=2, vad_trigger_level=0.0)

    # Single-item call uses match() and populates cache.
    out1 = conv.convert_batch([_tone(0.8, pad_silence=0.0)], speaker, [3])
    assert len(out1) == 1 and stub.matching_calls == 1 and len(stub.match_calls) == 1
    assert stub.match_calls[0][2] == 3

    # Multi-item same-speaker call hits cache and uses batched vocode().
    w_a = _tone(0.8, pad_silence=0.0)
    w_b = _tone(1.1, pad_silence=0.0)
    out2 = conv.convert_batch([w_a, w_b], speaker, [2, 6])
    assert len(out2) == 2
    assert stub.matching_calls == 1  # LRU cache hit
    assert conv.cache.hits == 1
    assert len(stub.vocode_shapes) == 1 and stub.vocode_shapes[0][0] == 2
    assert len(out2[0]) == (len(w_a) // 320) * 320
    assert len(out2[1]) == (len(w_b) // 320) * 320


def _build_fixture(tmp_path, n_sources=8):
    sf = pytest.importorskip('soundfile')
    src_dir = tmp_path / 'src'
    src_audio = src_dir / 'audio'
    src_audio.mkdir(parents=True)

    man1 = src_dir / 'manifest.1.jsonl'
    man2 = src_dir / 'manifest.2.jsonl'
    rows1, rows2 = [], []
    for i in range(n_sources):
        fn = src_audio / f'src_{i:03d}.flac'
        sf.write(fn, _tone(1.0 + 0.1 * (i % 4), freq=180.0 + 15 * i), 16000, subtype='PCM_16')
        row = {
            'audio_filepath': str(fn),
            'clean': str(fn),
            'always_fly': True,
            'duration': round(1.0 + 0.1 * (i % 4), 3),
            'text': f'lufthansa {i} climb flight level three four zero',
            'tts': f'Lufthansa {i}, climb flight level three four zero.',
            'target_lang': 'en-US',
            'lang': 'en',
            'role': 'atco' if i % 2 == 0 else 'pilot',
            'scenario': 'LKPR',
            'uid': f'kok11_{i:07d}',
            'engine': 'kokoro',
        }
        (rows1 if i < n_sources // 2 else rows2).append(row)
    # Add rows that must be ignored: clean=null and torn line.
    rows1.append({'uid': 'bad_noclean', 'engine': 'piper', 'clean': None, 'text': 'ignore me'})
    man1.write_text('\n'.join(json.dumps(r) for r in rows1) + '\n{"truncated\n', encoding='utf-8')
    man2.write_text('\n'.join(json.dumps(r) for r in rows2) + '\n', encoding='utf-8')

    prompts = tmp_path / 'prompts'
    (prompts / 'cs').mkdir(parents=True)
    (prompts / 'sk').mkdir(parents=True)
    sf.write(prompts / 'cs' / 'cs_long_1.wav', _tone(1.0, freq=160.0), 16000)
    sf.write(prompts / 'cs' / 'cs_long_2.wav', _tone(1.0, freq=170.0), 16000)
    sf.write(prompts / 'cs' / 'cs_short.wav', _tone(1.0, freq=260.0), 16000)
    sf.write(prompts / 'sk' / 'sk_long_1.wav', _tone(1.0, freq=190.0), 16000)
    prompt_rows = [
        {'lang': 'cs', 'speaker': '124710', 'gender': 'female', 'wav': 'cs/cs_long_1.wav', 'dur': 12.0},
        {'lang': 'cs', 'speaker': '124710', 'gender': 'female', 'wav': 'cs/cs_long_2.wav', 'dur': 11.0},
        {'lang': 'cs', 'speaker': '999999', 'gender': 'male', 'wav': 'cs/cs_short.wav', 'dur': 4.0},
        {'lang': 'sk', 'speaker': '555001', 'gender': 'male', 'wav': 'sk/sk_long_1.wav', 'dur': 24.0},
    ]
    (prompts / 'prompts.jsonl').write_text(
        '\n'.join(json.dumps(r) for r in prompt_rows) + '\n', encoding='utf-8'
    )
    return src_dir, prompts


def test_dry_run_end_to_end_and_resume(tmp_path, capsys):
    sf = pytest.importorskip('soundfile')
    src_dir, prompts = _build_fixture(tmp_path, n_sources=8)
    out = tmp_path / 'out'
    in_glob = f'{src_dir / "manifest.1.jsonl"},{src_dir / "manifest.2.jsonl"}'

    K.main([
        '--in-manifest', in_glob,
        '--prompts', str(prompts),
        '--out', str(out),
        '--num', '6',
        '--seed', '7',
        '--prefix', 'kdry',
        '--lang-weights', 'cs:3,sk:2',
        '--qc-batch', '3',
        '--batch-size', '2',
        '--dry-run',
    ])
    stdout = capsys.readouterr().out
    assert 'utts |' in stdout and 'min |' in stdout and 'x real time' in stdout

    man_path = out / 'manifest.7.jsonl'
    assert man_path.exists()
    rows = [json.loads(line) for line in man_path.read_text(encoding='utf-8').splitlines()]
    assert len(rows) == 6
    assert len(list((out / 'audio').glob('*.flac'))) == 6

    for r in rows:
        assert r['uid'].startswith('kdry7_')
        assert r['engine'] == 'knnvc'
        assert r['src_engine'] == 'kokoro'
        assert r['src_uid'].startswith('kok11_')
        assert r['always_fly'] is True
        assert r['audio_filepath'] == r['clean']
        assert r['accent'] == r['target_lang']
        assert r['target_lang'] in ('cs', 'sk')
        # Short cs speaker (4s) must not be picked when >=20s cs speaker exists.
        assert r['target_speaker'] != '999999'
        assert r['topk'] in K.TOPK_CHOICES
        assert r['qc_wer'] is None
        assert r['text'] and r['tts'] and r['role'] in ('atco', 'pilot') and r['scenario'] == 'LKPR'
        assert 0.5 <= r['duration'] <= 25.0

        info = sf.info(r['clean'])
        assert info.samplerate == 16000 and info.format == 'FLAC' and info.subtype == 'PCM_16'
        y, _ = sf.read(r['clean'], dtype='float32')
        assert np.max(np.abs(y)) == pytest.approx(0.9, abs=0.02)

    # Resume with same --num: nothing new written.
    K.main([
        '--in-manifest', in_glob,
        '--prompts', str(prompts),
        '--out', str(out),
        '--num', '6',
        '--seed', '7',
        '--prefix', 'kdry',
        '--dry-run',
    ])
    rows_after = [json.loads(line) for line in man_path.read_text(encoding='utf-8').splitlines()]
    assert [r['uid'] for r in rows_after] == [r['uid'] for r in rows]

    # Resume with larger --num after a simulated torn final line (no trailing newline).
    with man_path.open('ab') as bf:
        bf.write(b'{"uid": "torn_entry_no_newline')
    K.main([
        '--in-manifest', in_glob,
        '--prompts', str(prompts),
        '--out', str(out),
        '--num', '8',
        '--seed', '7',
        '--prefix', 'kdry',
        '--dry-run',
    ])
    rows_more = list(K.iter_jsonl(man_path))
    assert len(rows_more) == 8
    assert len({r['uid'] for r in rows_more}) == 8
    assert [r['uid'] for r in rows_more[:6]] == [r['uid'] for r in rows]


def test_dry_run_never_touches_torch_hub(tmp_path, monkeypatch):
    pytest.importorskip('soundfile')
    src_dir, prompts = _build_fixture(tmp_path, n_sources=4)

    def _forbid(*args, **kwargs):
        raise AssertionError('torch.hub must not be called in --dry-run')

    monkeypatch.setattr(K, 'load_knnvc_model', _forbid)
    out = tmp_path / 'out_offline'
    K.main([
        '--in-manifest', str(src_dir / 'manifest.*.jsonl'),
        '--prompts', str(prompts),
        '--out', str(out),
        '--num', '4',
        '--seed', '5',
        '--dry-run',
    ])
    assert len(list(K.iter_jsonl(out / 'manifest.5.jsonl'))) == 4


def test_batch_failure_isolates_single_bad_item(tmp_path):
    pytest.importorskip('soundfile')
    src_dir, prompts = _build_fixture(tmp_path, n_sources=4)
    out = tmp_path / 'out_iso'
    args = K.parse_args([
        '--in-manifest', str(src_dir / 'manifest.*.jsonl'),
        '--prompts', str(prompts),
        '--out', str(out),
        '--num', '4',
        '--seed', '1',
        '--batch-size', '4',
        '--dry-run',
    ])
    candidates = K.sample_sources(args.in_manifest, args.num, args.seed, args.prefix)
    speakers = K.group_speakers(K.iter_jsonl(prompts / 'prompts.jsonl'), prompts)
    targets = K.TargetPool([speakers[0]], weights={'cs': 1.0}, min_speaker_sec=0.0)

    class FlakyBatchConverter(K.DryRunConverter):
        def convert_batch(self, wavs, speaker, topks):
            if len(wavs) > 1:
                raise RuntimeError('simulated batch failure')
            # Fail only the very first single-item call, succeed on the rest.
            if not hasattr(self, '_failed_once'):
                self._failed_once = True
                raise RuntimeError('simulated single bad item')
            return super().convert_batch(wavs, speaker, topks)

    n_ok = K.run(args, FlakyBatchConverter(), targets, candidates, set(), out / 'manifest.1.jsonl')
    assert n_ok == 3
    assert len(list(K.iter_jsonl(out / 'manifest.1.jsonl'))) == 3


def test_robust_to_bad_item_and_aborts_after_50_consecutive_failures(tmp_path):
    pytest.importorskip('soundfile')
    src_dir, prompts = _build_fixture(tmp_path, n_sources=6)

    # Corrupt one source FLAC: run must still complete remaining items without crashing.
    (src_dir / 'audio' / 'src_000.flac').write_bytes(b'not a valid flac file')
    out_ok = tmp_path / 'out_ok'
    K.main([
        '--in-manifest', str(src_dir / 'manifest.*.jsonl'),
        '--prompts', str(prompts),
        '--out', str(out_ok),
        '--num', '5',
        '--seed', '3',
        '--dry-run',
    ])
    rows = [json.loads(l) for l in (out_ok / 'manifest.3.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(rows) == 5

    # 55 missing source files -> must abort after 50 consecutive failures.
    bad_man = tmp_path / 'all_bad.jsonl'
    bad_rows = [
        {'uid': f'b{i}', 'engine': 'kokoro', 'clean': str(tmp_path / f'missing_{i}.flac'), 'text': 'roger'}
        for i in range(55)
    ]
    bad_man.write_text('\n'.join(json.dumps(r) for r in bad_rows) + '\n', encoding='utf-8')
    with pytest.raises(RuntimeError, match='50 consecutive'):
        K.main([
            '--in-manifest', str(bad_man),
            '--prompts', str(prompts),
            '--out', str(tmp_path / 'out_bad'),
            '--num', '55',
            '--seed', '9',
            '--dry-run',
        ])


def test_human_pool_rows_are_valid_targets(tmp_path):
    """asr/human_twins.py pool rows (absolute wav, dur) group into one multi-clip reference set per speaker."""
    import json as _json
    rows = [{'uid': f'hum_cs_{i}', 'wav': str(tmp_path / f'{i}.flac'), 'dur': 6.0, 'lang': 'cs', 'speaker': '42',
             'gender': 'female'} for i in range(3)]
    (tmp_path / 'manifest.jsonl').write_text(''.join(_json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    spk = K.group_speakers(K.iter_jsonl(tmp_path / 'manifest.jsonl'), tmp_path)
    assert len(spk) == 1 and len(spk[0].wavs) == 3 and spk[0].total_dur == 18.0
