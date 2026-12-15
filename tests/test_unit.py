"""Unit tests for Tetu Synth ATC (TSA) — offline, lightweight, fast."""
import json
import os
import sys
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_package_imports():
    import tsa
    from tsa import atc_text, fr_gen, metrics4, paths, radio4

    assert tsa.__version__
    assert os.path.isdir(paths.DATA_DIR)
    assert callable(atc_text.sample)
    assert callable(fr_gen.sample)
    assert callable(radio4.Channel)
    assert callable(metrics4.wer_counts)


def test_paths_utf8_roundtrip_and_cb_python(tmp_path):
    from tsa import paths as P

    sample = {'text': 'piste vingt deux gauche nœuds qnh zéro', 'ipa': 'nø ʁa.daʁ'}
    fp = tmp_path / 'sample.json'
    P.write_json(str(fp), sample, ensure_ascii=False, indent=1)
    loaded = P.read_json(str(fp))
    assert loaded == sample
    if os.name == 'nt':
        assert P.CB_PYTHON.endswith(('python.exe', 'python'))
    else:
        assert P.CB_PYTHON.endswith('python')


def test_atc_text_determinism_and_scenarios():
    from tsa import atc_text as T

    t1, s1, m1 = T.sample(T.Gen(123))
    t2, s2, m2 = T.sample(T.Gen(123))
    assert (t1, s1, m1) == (t2, s2, m2)
    assert len(T.SCENARIOS) >= 35
    seen = set()
    for i in range(600):
        txt, segs, meta = T.sample(T.Gen(i))
        assert txt == txt.lower()
        assert segs
        seen.add(meta['scenario'])
    assert len(seen) >= 20


def test_fr_gen_invariants_and_swiss_numbers():
    from tsa import fr_gen as F

    assert F.num(70, swiss=True) == 'septante'
    assert F.num(90, swiss=True) == 'nonante'
    assert F.num(80, swiss=True, huitante=True) == 'huitante'
    assert F.num(80, swiss=False) == 'quatre vingts'

    for seed in range(500):
        s = F.sample(seed)
        assert s['lang'] == 'fr'
        assert s['text'] == s['text'].lower()
        assert s['tts'].endswith('.')
        assert s['tts'].count(',') <= 2


@pytest.mark.parametrize('style', ['atco2', 'uwb', 'wild'])
@pytest.mark.parametrize('role', ['pilot', 'atco'])
def test_radio4_channel_reproducible_and_valid(style, role):
    from tsa import radio4 as R4

    rng = np.random.default_rng(1)
    speech = (0.1 * rng.standard_normal(16000 * 2)).astype(np.float32)
    ch = R4.Channel(style=style)
    z1, info1 = ch(speech, np.random.default_rng(42), role=role)
    z2, info2 = ch(speech, np.random.default_rng(42), role=role)
    assert np.allclose(z1, z2)
    assert info1 == info2
    assert z1.dtype == np.float32
    assert np.isfinite(z1).all()
    assert np.abs(z1).max() <= 1.01
    assert info1['style'] == style
    if style == 'wild':
        assert info1['subprofile'] in R4.WILD_SUBPROFILES
    if role == 'atco':
        assert info1['scene'] == 'room'
    else:
        assert info1['scene'] in R4.AIRCRAFT


@pytest.mark.parametrize('sub', ['voip_stream', 'handheld_harsh', 'heterodyne', 'clean_digital'])
def test_radio4_wild_subprofiles(sub):
    from tsa import radio4 as R4

    speech = (0.1 * np.random.default_rng(3).standard_normal(16000 * 2)).astype(np.float32)
    z, info = R4.Channel(style='wild', subprofile=sub)(speech, np.random.default_rng(9), role='pilot')
    assert info['style'] == 'wild'
    assert info['subprofile'] == sub
    assert np.isfinite(z).all()


def test_metrics4_wer_and_signal():
    from tsa import metrics4 as M

    ref = M.norm_words("air france one two zero", 'en')
    hyp = M.norm_words("air france one two zero", 'en')
    assert M.wer_counts(ref, hyp) == (0, 5)
    e, n = M.wer_counts(ref, M.norm_words("air france one three zero", 'en'))
    assert (e, n) == (1, 5)

    x = (0.05 * np.random.default_rng(0).standard_normal(16000)).astype(np.float32)
    meas = M.measure(x)
    assert 'wide' in meas and 'sp_range' in meas and np.isfinite(meas['sp_range'])


def test_version_consistency():
    import re
    import tsa

    pyproject = open(os.path.join(ROOT, 'pyproject.toml'), encoding='utf-8').read()
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.M)
    assert m and m.group(1) == tsa.__version__


def test_generate_dataset_dry_run_speaker_disjoint_and_resume(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import generate_dataset as GD

    out = tmp_path / 'ds'
    s1 = GD.main(['--out', str(out), '--num-en', '40', '--num-fr', '40', '--val-ratio', '0.2', '--dry-run'])
    assert s1['total_planned'] == 80
    assert s1['written'] == 80
    assert s1['speaker_overlap'] == 0
    assert s1['train_unique_speakers'] > 0
    assert s1['val_unique_speakers'] > 0

    train_lines = [json.loads(l) for l in (out / 'train.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    val_lines = [json.loads(l) for l in (out / 'val.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    assert len(train_lines) + len(val_lines) == 80
    GD.verify_speaker_disjoint(train_lines + val_lines)

    # Resuming should write 0 new items
    s2 = GD.main(['--out', str(out), '--num-en', '40', '--num-fr', '40', '--val-ratio', '0.2', '--dry-run', '--resume'])
    assert s2['written'] == 0


def test_all_scenarios_and_airlines_integrity():
    from tsa import atc_text as T

    names = [s['name'] for s in T.SCENARIOS]
    assert len(names) == len(set(names)) == 50
    for s in T.SCENARIOS:
        assert s['rwy'], f"Empty runways for {s['name']}"
        assert s['wpt'], f"Empty waypoints for {s['name']}"
        assert s['dest'], f"Empty destinations for {s['name']}"
        assert 'twr' in s['fac'], f"Missing twr facility for {s['name']}"
        for w in s['wpt']:
            assert w == w.lower(), f"Uppercase waypoint {w} in {s['name']}"
    assert len(T.AIRLINES) == 176
    assert len({a for a, _, _ in T.AIRLINES}) == len(T.AIRLINES)
    tels = {a for a, _, _ in T.AIRLINES}
    for s in T.SCENARIOS:          # home-base airline mixes must reference known telephony designators
        for a, w in s.get('airlines', []):
            assert a in tels and w > 0, f"Unknown local airline {a} in {s['name']}"


def test_enroute_phraseology():
    from tsa import atc_text as T

    sc = next(s for s in T.SCENARIOS if s['name'] == 'LKAA')
    kinds = set()
    for i in range(400):
        g = T.Gen(f'enr-{i}')
        cs = g.callsign(sc, 'any')
        u = T.Utt('en')
        kind = g._enroute(u, sc, cs, 'atco' if i % 2 else 'pilot')
        txt = u.transcript()
        assert kind.startswith('enroute_') and txt.strip() and '  ' not in txt, (kind, txt)
        assert all(t[1] in ('en', 'cs', 'sk') for t in u.toks if t[0]), u.toks
        kinds.add(kind)
    assert len(kinds) >= 15


def test_minimal_turns_short_and_callsign_centred():
    from tsa import atc_text as T

    sc = next(s for s in T.SCENARIOS if s['name'] == 'LKAA')
    full = 0
    for i in range(200):
        g = T.Gen(f'min-{i}')
        cs = g.callsign(sc, 'any')
        u = T.Utt('en')
        kind = g._minimal(u, sc, cs, 'atco' if i % 2 else 'pilot')
        txt = u.transcript()
        spoken = ' '.join(t[0] for t in cs['toks']('en') if t[0])
        assert kind.startswith('minimal_') and txt.strip(), (kind, txt)
        full += spoken.split()[0] in txt.split()          # digits are re-drawn
        assert len(txt.split()) <= max(len(spoken.split()) + 6, 10), txt   # bare frequency readbacks run to ~9 words
    # real short turns often abbreviate the callsign ('six one lima xray') or drop it: most, not all, keep it
    assert 60 <= full < 200, full


def test_radio4_extreme_inputs_safe():
    from tsa import radio4 as R4

    cases = [
        (0.05 * np.random.default_rng(1).standard_normal(1280)).astype(np.float32),
        np.zeros(16000, dtype=np.float32),
        np.sign(np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32),
    ]
    for st in ('atco2', 'uwb', 'wild'):
        ch = R4.Channel(style=st)
        for sig in cases:
            z, _ = ch(sig, np.random.default_rng(7), role='pilot')
            assert z.dtype == np.float32 and len(z) > 0 and np.isfinite(z).all()


def test_tstretch_atempo_chain():
    from tsa import tstretch as TS

    assert TS._atempo_chain(1.25) == 'atempo=1.2500'
    assert TS._atempo_chain(2.5) == 'atempo=2.0000,atempo=1.2500'
    assert TS._atempo_chain(0.25) == 'atempo=0.5000,atempo=0.5000'


def test_generate_dataset_config_override_and_clean_rerun(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import generate_dataset as GD

    cfg_path = tmp_path / 'cfg.json'
    cfg_path.write_text(json.dumps({'num_en': 30, 'num_fr': 30, 'styles': ['atco2', 'wild'], 'style_weights': [0.7, 0.3]}), encoding='utf-8')
    out = tmp_path / 'ds_cfg'
    # CLI --num-en 10 must override config num_en=30
    s1 = GD.main(['--config', str(cfg_path), '--out', str(out), '--num-en', '10', '--dry-run'])
    assert s1['total_planned'] == 40
    assert s1['styles'] == ['atco2', 'wild']

    # Re-running without --resume must not duplicate JSONL lines
    GD.main(['--config', str(cfg_path), '--out', str(out), '--num-en', '10', '--dry-run'])
    n_lines = sum(
        len([l for l in (out / f'{sp}.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()])
        for sp in ('train', 'val') if (out / f'{sp}.jsonl').exists()
    )
    assert n_lines == 40


def test_vox_refs2_catalog_and_merge():
    import csv
    from tsa import paths as P
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import select_refs as SR

    with open(P.VOX_REFS2_CSV, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    spks = [r['spk'] for r in rows]
    assert len(spks) == len(set(spks)) >= 320
    pool = [r for r in rows if SR.passes_radio_filter(r)]
    assert len(pool) >= 220
    assert sum(r['gender'] == 'female' for r in pool) >= 70
    assert sum(r['gender'] == 'male' for r in pool) >= 145
    # Verify no broken-alignment or high-reverb outliers pass the filter
    for r in pool:
        assert 5.0 <= float(r['art_rate']) <= 9.0
        assert float(r['t20']) <= 85.0
        assert float(r['seg_dur']) >= 4.5


def test_select_refs_merge_catalogs():
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import select_refs as SR

    ok_metrics = {'f0_sd': '2.0', 'art_rate': '6.0', 'sig': '3.6', 'bak': '3.9', 'pause_frac': '0.10', 't20': '40.0', 'seg_dur': '6.5'}
    bad_metrics = {'f0_sd': '2.0', 'art_rate': '13.1', 'sig': '3.6', 'bak': '3.9', 'pause_frac': '0.10', 't20': '165.0', 'seg_dur': '6.5'}
    a = [
        {'spk': '1', 'score': '2.5', 'file': 'a_clean.wav', **ok_metrics},
        {'spk': '2', 'score': '1.0', 'file': 'b.wav', **ok_metrics},
    ]
    b = [
        # Higher raw score but FAILS art_rate/t20 bounds: must NOT displace a_clean.wav
        {'spk': '1', 'score': '15.8', 'file': 'a_outlier.wav', **bad_metrics},
        {'spk': '2', 'score': '4.0', 'file': 'b_better.wav', **ok_metrics},
        {'spk': '3', 'score': '3.0', 'file': 'c.wav', **ok_metrics},
    ]
    merged = SR.merge_catalogs(a, b)
    by_spk = {r['spk']: r['file'] for r in merged}
    assert by_spk == {'1': 'a_clean.wav', '2': 'b_better.wav', '3': 'c.wav'}
    assert [r['spk'] for r in merged] == ['2', '3', '1']


def test_fr_and_en_phraseology_hardened_invariants():
    import re
    from tsa import atc_text as T, fr_gen as F

    assert len(F.TTS_RESPELL) >= 82
    for seed in range(1500):
        s = F.sample(seed)
        t = s['text']
        assert 'un heures' not in t
        if s['cs_kind'] in ('ga', 'heli') and s['kind'] in ('speed', 'descend'):
            assert not re.search(r'(deux|trois) cent[s]?(?: (?!degrés)\w+){0,4} nœuds', t)
        assert not re.search(r'\b(niveau [\w ]+|cap [\w ]+) correction \1\b', t)
        assert not re.search(r'pour (london|geneva|frankfurt|algiers|basel|warsaw|vienna|moscow)\b', t)
        assert not re.search(r'.+\b(station appelante répétez|deux stations en même temps)\b', t)

    for seed in range(1500):
        txt, _, meta = T.sample(T.Gen(f'inv-{seed}'))
        assert not txt.endswith('vacate via')
        assert not re.search(r'\b(flight level [\w ]+) correction \1\b', txt)
        if meta['lang'] == 'en':
            assert txt.isascii(), f'Non-ASCII EN transcript: {txt}'
            assert not ('decimal' in txt and re.search(r'\bdecimal(?: \w+){0,2} (double|triple)\b', txt))
            assert not ('taxi to holding point' in txt and ('descend' in txt or 'climb' in txt or 'direct ' in txt))
            assert not re.search(r'.+\b(station calling say again callsign|two stations transmitting say again)\b', txt)
        if meta['role'] == 'atco':
            assert 'pan pan pan pan requesting' not in txt
            assert 'minimum fuel requesting' not in txt
        else:
            assert 'roger pan pan' not in txt
            assert 'roger minimum fuel' not in txt


def test_tstretch_invalid_factor_and_generate_dataset_validation(tmp_path):
    from tsa import metrics4 as M, paths as P, radio4 as R4, tstretch as TS
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import generate_dataset as GD

    for bad_f in (0, -1.2, float('inf'), float('nan')):
        with pytest.raises(ValueError):
            TS._atempo_chain(bad_f)
    with pytest.raises(ValueError):
        TS.stretch(np.zeros(1600, dtype=np.float32), 1.2, engine='unknown')

    # Ligature preservation in French WER normalization
    assert M.norm_words('deux cent nœuds', 'fr') == M.norm_words('deux cent noeuds', 'fr')

    # eval_parquet rejects non-corpus styles like 'wild'
    with pytest.raises(ValueError):
        P.eval_parquet('wild')

    # radio4 empty input raises ValueError; tiny 10-sample input works safely even with squelch
    with pytest.raises(ValueError):
        R4.Channel('atco2')(np.zeros(0, dtype=np.float32), np.random.default_rng(0))
    z_tiny, _ = R4.Channel('uwb')(np.ones(10, dtype=np.float32) * 0.1, np.random.default_rng(1))
    assert z_tiny.dtype == np.float32 and np.isfinite(z_tiny).all()

    with pytest.raises(ValueError):
        GD.main(['--out', str(tmp_path / 'bad1'), '--styles', '', '--dry-run'])
    with pytest.raises(ValueError):
        GD.main(['--out', str(tmp_path / 'bad2'), '--styles', 'atco2,uwb', '--style-weights', '0,0', '--dry-run'])
    with pytest.raises(ValueError):
        GD.main(['--out', str(tmp_path / 'bad3'), '--styles', 'atco2,uwb', '--style-weights', '0.5,0.3,0.2', '--dry-run'])
    with pytest.raises(ValueError):
        GD.main(['--out', str(tmp_path / 'bad4'), '--seed', '-1', '--dry-run'])

    # Non-resume rerun must purge stale _fr_cand directory
    ds_dir = tmp_path / 'clean_cand'
    stale = ds_dir / '_fr_cand' / 'stale.wav'
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_bytes(b'old')
    GD.main(['--out', str(ds_dir), '--num-en', '4', '--num-fr', '4', '--dry-run'])
    assert not stale.exists()


def test_voices_accent_rules_no_r_to_t_and_zero_strength():
    import random
    from tsa import voices as V

    sample_ipa = 'ˈɹɑːdʒɚ ˈɹʌnweɪ θɹiː'
    # s=0.0 must never rewrite any phoneme across all 21 EN accents
    for acc, rules in V.ACCENTS_EN.items():
        assert V.apply_rules(sample_ipa, rules, 0.0, random.Random(0)) == sample_ipa
    # es/tr/el/hi must tap /r/ -> ɾ, never corrupt /r/ into /t/
    for acc in ('es', 'tr', 'el', 'hi'):
        out = V.apply_rules(sample_ipa, V.ACCENTS_EN[acc], 1.0, random.Random(42))
        assert 'ˈtɑː' not in out and 'ˈtʌn' not in out, f'{acc} corrupted /r/ -> /t/: {out}'
    # FR accents at s=0.0 leave IPA intact
    fr_ipa = 'ʁy pyst dœ'
    for acc, rules in V.ACCENTS_FR.items():
        assert V.apply_fr_rules(fr_ipa, rules, 0.0, random.Random(0)) == fr_ipa


def test_gen_choose_accent_european_airports_and_ascii_fold():
    import random
    from tsa import atc_text as T, gen as G

    # Every scenario prefix and airline home country must be covered
    prefixes = {s['name'][:2] for s in T.SCENARIOS}
    for pref in prefixes:
        assert pref in G.ATCO_ACC or any(s['name'] in G.ATCO_ACC for s in T.SCENARIOS if s['name'].startswith(pref))
    homes = {h for _, h, _ in T.AIRLINES if h != 'eu'}
    for h in homes:
        assert h in G.HOME_ACC, f'Missing airline home in HOME_ACC: {h}'

    # Spot-check local ATCO accents (EGLL -> native UK, EDDF -> de, EHAM -> nl)
    rng = random.Random(7)
    egll_acc = [G.choose_accent({'lang': 'en', 'role': 'atco', 'scenario': 'EGLL'}, 'uk', rng) for _ in range(200)]
    assert egll_acc.count('native') > 50
    assert G.ascii_fold('vent deux cent nœuds') == 'vent deux cent noeuds'


def test_fr_quality_wer_aliases_and_lev():
    from tsa import fr_quality as Q

    assert Q.lev(list('abc'), list('abc')) == 0
    assert Q.lev(list('abc'), list('axc')) == 1
    wer_val, errs, n = Q.wer('juliett whiskey hotel deux cent nœuds', 'juliette whisky hôtel deux cent noeuds')
    assert errs == 0 and wer_val == 0.0 and n == 6


def test_generate_dataset_plan_determinism_and_gender_balance():
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import generate_dataset as GD

    p1 = GD.build_plan(20, 40, ['atco2', 'uwb', 'wild'], [0.4, 0.4, 0.2], val_ratio=0.2, seed=77)
    p2 = GD.build_plan(20, 40, ['atco2', 'uwb', 'wild'], [0.4, 0.4, 0.2], val_ratio=0.2, seed=77)
    assert p1['records'] == p2['records']
    fr_recs = [r for r in p1['records'] if r['lang'] == 'fr']
    genders = {p1['fr_by_spk'][r['speaker_id']][0]['gender'] for r in fr_recs}
    assert genders == {'female', 'male'}


def test_generate_dataset_stratification_l2_routing_and_sharding(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import generate_dataset as GD

    plan = GD.build_plan(500, 200, ['atco2', 'uwb', 'wild'], [0.4, 0.4, 0.2], val_ratio=0.1, seed=2026)
    # 1. Stratified FR val split must have proportional female speakers (>= 6 of ~22, not 3)
    val_fr_spks = plan['fr_pools']['val']
    val_fr_f = sum(plan['fr_by_spk'][s][0]['gender'] == 'female' for s in val_fr_spks)
    assert val_fr_f >= 6, f'Expected stratified female speakers in val, got {val_fr_f}/{len(val_fr_spks)}'

    # 2. EN l2:* accents routed strictly to l2arctic speakers; non-l2:* to native EN speakers
    en_recs = [r for r in plan['records'] if r['lang'] == 'en']
    l2_recs = [r for r in en_recs if r['accent'].startswith('l2:')]
    non_l2_recs = [r for r in en_recs if not r['accent'].startswith('l2:')]
    assert len(l2_recs) > 10
    assert all('l2arctic' in r['speaker_id'] for r in l2_recs)
    assert all('l2arctic' not in r['speaker_id'] for r in non_l2_recs)

    # 3. Distributed sharding partitions records cleanly without overlap
    d0, d1 = tmp_path / 's0', tmp_path / 's1'
    s0 = GD.main(['--out', str(d0), '--num-en', '30', '--num-fr', '30', '--num-shards', '2', '--shard-index', '0', '--dry-run'])
    s1 = GD.main(['--out', str(d1), '--num-en', '30', '--num-fr', '30', '--num-shards', '2', '--shard-index', '1', '--dry-run'])
    assert s0['total_planned'] + s1['total_planned'] == 60
    p0_ids = {r['id'] for r in json.loads((d0 / 'plan.json').read_text(encoding='utf-8'))}
    p1_ids = {r['id'] for r in json.loads((d1 / 'plan.json').read_text(encoding='utf-8'))}
    assert not (p0_ids & p1_ids) and len(p0_ids | p1_ids) == 60

    # 4. Uniform Parquet row normalizer returns identical schema keys for EN and FR
    en_row = GD._normalize_parquet_row({'id': 'en_1', 'lang': 'en', 'channel': {'cnr': 20.0, 'bad': True}}, embed_audio=True)
    fr_row = GD._normalize_parquet_row({'id': 'fr_1', 'lang': 'fr', 'per': 0.05, 'channel': {'subprofile': 'voip_stream'}}, embed_audio=True)
    assert set(en_row.keys()) == set(fr_row.keys())
    assert en_row['cnr'] == 20.0 and en_row['bad'] is True and fr_row['subprofile'] == 'voip_stream'


def test_voices_de_french_accent_and_get_models_active():
    import random
    from tsa import voices as V
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import get_models as GM

    # German accent in French must actively devoice final voiced consonants
    out = V.apply_fr_rules('bɑɡ dʁwat ʁuʒ', V.ACCENTS_FR['de'], 1.0, random.Random(1))
    assert out != 'bɑɡ dʁwat ʁuʒ'
    assert len(GM.ACTIVE_EN_MODELS) == 21
    assert all('-low' not in m and '-x_low' not in m and 'coqui' not in m for m in GM.ACTIVE_EN_MODELS)


def test_atc_metrics_wer_cer_digits_and_callsign():
    from tsa import atc_metrics as AM

    perfect = AM.score_utterance(
        'lufthansa four two seven charlie climb flight level two four zero',
        'lufthansa four two seven charlie climb flight level two four zero',
        lang='en',
    )
    assert perfect['wer'] == 0.0 and perfect['cer'] == 0.0
    assert perfect['num_err'] == 0 and perfect['num_n'] == 6
    assert perfect['cs_present'] is True and perfect['cs_exact'] is True and perfect['cs_f1'] == 1.0

    # Wrong flight level digit but intact callsign
    digit_err = AM.score_utterance(
        'speed bird one two three climb flight level two four zero',
        'speed bird one two three climb flight level three four zero',
        lang='en',
    )
    assert digit_err['cs_exact'] is True
    assert digit_err['num_err'] == 1 and digit_err['num_n'] == 6

    # French callsign + ligature preservation
    fr_ok = AM.score_utterance(
        'air france deux cent dix vitesse deux cent nœuds',
        'air france deux cent dix vitesse deux cent noeuds',
        lang='fr',
    )
    assert fr_ok['wer'] == 0.0 and fr_ok['cs_exact'] is True and fr_ok['num_err'] == 0

    summary = AM.evaluate_predictions([
        {'ref': 'lufthansa four two seven climb flight level two zero zero',
         'hyp': 'lufthansa four two seven climb flight level two zero zero', 'corpus': 'atco2'},
        {'ref': 'swiss one zero five turn left heading two seven zero',
         'hyp': 'swiss one zero six turn left heading two seven zero', 'corpus': 'uwb'},
    ], group_by='corpus')
    assert summary['overall']['n'] == 2
    assert summary['overall']['callsign_exact_pct'] == 50.0
    assert summary['overall']['digit_wer_pct'] > 0
    assert set(summary['by_corpus'].keys()) == {'atco2', 'uwb'}


def test_torch_augment_radio_augment_reproducible_and_valid():
    from tsa import torch_augment as TA

    speech = (0.1 * np.random.default_rng(11).standard_normal(16000)).astype(np.float32)
    aug = TA.RadioAugment(styles=('atco2', 'uwb', 'wild'), weights=(0.4, 0.4, 0.2), p_apply=1.0)
    z1, i1 = aug(speech, role='pilot', lang='en', rng=np.random.default_rng(99), return_info=True)
    z2, i2 = aug(speech, role='pilot', lang='en', rng=np.random.default_rng(99), return_info=True)
    assert np.allclose(z1, z2) and i1 == i2
    assert z1.dtype == np.float32 and np.isfinite(z1).all() and i1['applied'] is True

    # p_apply=0.0 returns clean speech untouched
    aug_clean = TA.RadioAugment(p_apply=0.0)
    z_clean, i_clean = aug_clean(speech, role='atco', lang='fr', rng=np.random.default_rng(1), return_info=True)
    assert np.allclose(z_clean, speech) and i_clean['applied'] is False

    with pytest.raises(ValueError):
        TA.RadioAugment(styles=(), weights=())
    with pytest.raises(ValueError):
        aug(np.zeros(0, dtype=np.float32))


def test_radio4_crosstalk_noise_only_and_v16_effects():
    from tsa import radio4 as R4, torch_augment as TA

    rng = np.random.default_rng(123)
    s1 = (0.12 * rng.standard_normal(16000 * 2)).astype(np.float32)
    s2 = (0.12 * rng.standard_normal(16000 * 2)).astype(np.float32)

    # Real 2-voice co-channel heterodyne crosstalk
    ch_het = R4.Channel(style='wild', subprofile='heterodyne')
    z_a, info_a = ch_het(s1, np.random.default_rng(5), role='pilot', interferer=s2)
    z_b, info_b = ch_het(s1, np.random.default_rng(5), role='pilot', interferer=s2)
    assert np.allclose(z_a, z_b) and info_a == info_b
    assert info_a['crosstalk'] is True
    assert np.isfinite(z_a).all() and z_a.dtype == np.float32

    # VHF noise/squelch-only negative clips across all styles
    for st in ('atco2', 'uwb', 'wild'):
        zn, infn = R4.Channel(style=st).noise_only(2.0, np.random.default_rng(7))
        assert zn.dtype == np.float32 and len(zn) == 32000 and np.isfinite(zn).all()
        assert infn['noise_only'] is True and infn['style'] == st
        assert float(np.sqrt(np.mean(zn ** 2))) > 1e-4

    # Exercise voip_stream (lossy_codec + early_cut) and handheld_harsh (squelch_chatter + early_cut)
    for sub in ('voip_stream', 'handheld_harsh'):
        ch_s = R4.Channel(style='wild', subprofile=sub)
        for seed in range(12):
            z, _ = ch_s(s1, np.random.default_rng(seed), role='pilot')
            assert z.dtype == np.float32 and len(z) > 0 and np.isfinite(z).all()

    # RadioAugment noise_only + interferer forwarding
    aug = TA.RadioAugment(styles=('wild',), weights=(1.0,), p_apply=1.0)
    zn2, infn2 = aug.noise_only(1.5, rng=np.random.default_rng(4), return_info=True)
    assert len(zn2) == 24000 and infn2['noise_only'] is True and np.isfinite(zn2).all()


def test_v16_en_fr_phraseology_and_exchanges():
    from tsa import atc_text as T, fr_gen as F

    assert len(F.TTS_RESPELL) >= 100

    # Paired coherent ATCO -> Pilot exchanges (EN & FR)
    for seed in range(30):
        (en_atco_t, en_atco_s, en_atco_m), (en_pil_t, en_pil_s, en_pil_m) = T.sample_exchange(seed)
        assert en_atco_m['role'] == 'atco' and en_pil_m['role'] == 'pilot'
        assert en_atco_m['callsign'] == en_pil_m['callsign']
        assert en_atco_m['scenario'] == en_pil_m['scenario']
        assert en_atco_t.isascii() and en_pil_t.isascii()
        assert en_atco_s and en_pil_s

        fr_atco, fr_pil = F.sample_exchange(seed)
        assert fr_atco['role'] == 'atco' and fr_pil['role'] == 'pilot'
        assert fr_atco['callsign'] == fr_pil['callsign']
        assert fr_atco['scenario'] == fr_pil['scenario']
        assert fr_atco['tts'].endswith('.') and fr_pil['tts'].endswith('.')

    # Rich v1.6.0 EN features appear across sample corpus
    en_txts = []
    for i in range(2500):
        txt, _, m = T.sample(T.Gen(f'v16-en-{i}'))
        if m['lang'] == 'en':
            en_txts.append(txt)
    assert any('mach point' in t for t in en_txts)
    assert any('gusting' in t for t in en_txts)
    assert any('feet per minute or greater' in t for t in en_txts)
    assert any(any(e in t for e in ('zero zero five', 'zero one zero', 'zero one five', 'zero three zero')) for t in en_txts)

    # Rich v1.6.0 FR features appear across sample corpus
    fr_samples = [F.sample(20000 + i) for i in range(2500)]
    assert any('mach zéro point' in s['text'] for s in fr_samples)
    assert any('pieds minute minimum' in s['text'] for s in fr_samples)
    assert any(len(s['text'].split()) <= 3 for s in fr_samples)
    assert any(s['code_switch'] is True for s in fr_samples)


def test_generate_dataset_noise_only_ratio_and_fr_batch(tmp_path):
    from tsa import fr_quality as Q
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import generate_dataset as GD

    out = tmp_path / 'ds_noise'
    s = GD.main([
        '--out', str(out), '--num-en', '20', '--num-fr', '20',
        '--noise-only-ratio', '0.15', '--val-ratio', '0.2', '--dry-run',
    ])
    assert s['noise_records'] == 6
    assert s['total_planned'] == 46
    assert s['speaker_overlap'] == 0
    recs = json.loads((out / 'plan.json').read_text(encoding='utf-8'))
    noise_recs = [r for r in recs if r['role'] == 'noise']
    assert len(noise_recs) == 6
    assert all(r['text'] == '' and r['lang'] == 'noise' for r in noise_recs)
    GD.verify_speaker_disjoint(recs)

    with pytest.raises(ValueError):
        GD.main(['--out', str(tmp_path / 'bad_noise'), '--noise-only-ratio', '0.8', '--dry-run'])

    # fr_quality batch helper edge cases (offline, no model load on empty list)
    assert Q.asr_batch([]) == []
    prepped = Q._prep_wav(np.ones(1000, dtype=np.float32))
    assert len(prepped) == 9000 and abs(float(np.abs(prepped).max()) - 0.9) < 1e-4


def test_disfluent_fillers_spoken_not_labelled():
    import random as _r
    from tsa import atc_text as T
    n_fill = n_corr = 0
    for i in range(300):
        g = T.Gen(f'disfl{i}')
        u, meta = g.build()
        if u.lang != 'en':
            continue
        before = u.transcript().split()
        T.disfluent(u, _r.Random(i))
        label = u.transcript().split()
        spoken = ' '.join(t for _, t in u.segments()).replace(',', ' ').split()
        assert not set(label) & {'uh', 'um', 'er', 'eh', 'uhm'}
        n_fill += any(w in ('uh', 'um', 'er', 'eh', 'uhm') for w in spoken)
        if 'correction' in label and 'correction' not in before:
            n_corr += 1
        assert len(label) >= len(before)
    assert n_fill > 50 and n_corr > 0


def test_czech_greetings_spoken_not_labelled():
    from tsa import atc_text as T
    sys.path.insert(0, os.path.join(ROOT, 'asr'))
    from atc_norm import tsa_relabel
    n_spoken = 0
    for i in range(3000):
        u, meta = T.Gen(f'czg{i}').build()
        label = u.transcript().split()
        spoken = ' '.join(t for _, t in u.segments()).replace(',', ' ').split()
        assert not {'ahoj', 'dobry', 'diky', 'shledanou'} & set(label)
        n_spoken += any(w in ('ahoj', 'dobrý', 'díky', 'shledanou') for w in spoken)
    assert n_spoken > 10
    assert tsa_relabel('ahoj praha radar dobry den lufthansa one warszawa radar munchen') == \
        'praha radar lufthansa one warsaw radar munich'


def test_tempo_augment_variable_rate():
    import random as _r
    import torch
    sys.path.insert(0, os.path.join(ROOT, 'asr'))
    import train_nemotron as TR
    feats = torch.arange(400, dtype=torch.float32)[None, :, None].repeat(2, 1, 4)
    att = torch.ones(2, 400, dtype=torch.long)
    f, a = TR.tempo_augment(feats.clone(), att, _r.Random(0), p=1.0, rate=(1.3, 1.3), vary=0.3)
    m = int(a[0].sum())
    assert abs(m - 400 / 1.3) <= 1 and (a[0, m:] == 0).all()
    x = f[0, :m, 0]
    assert x[0] == 0 and abs(float(x[-1]) - 399) < 1e-3          # covers the whole utterance
    d = x[1:] - x[:-1]
    assert (d > 0).all() and float(d.max() / d.min()) > 1.3     # monotonic, with a varying local rate
