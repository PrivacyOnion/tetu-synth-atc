"""CPU checks for the human-vs-TTS twin adversary (--adv-human) and asr/human_twins.py. No model or downloads."""
import json
import types
import warnings

import numpy as np
import pytest

torch = pytest.importorskip('torch', reason='the adversary requires the optional ASR dependencies')

from asr import human_twins as ht
from asr import train_nemotron as tr

warnings.filterwarnings('ignore', message='.*autocast.*')


def _write(path, rows):
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


def test_load_twin_pairs_joins_on_twin_of_and_drops_missing_audio(tmp_path):
    a = tmp_path / 'a.flac'
    a.write_bytes(b'x')
    b = tmp_path / 'b.flac'
    b.write_bytes(b'x')
    _write(tmp_path / 'h.jsonl', [{'uid': 'h1', 'clean': str(a), 'audio_filepath': str(a)},
                                  {'uid': 'h2', 'clean': str(tmp_path / 'gone.flac'), 'audio_filepath': 'x'}])
    _write(tmp_path / 't.jsonl', [{'uid': 't1', 'twin_of': 'h1', 'clean': str(b), 'audio_filepath': str(b)},
                                  {'uid': 't2', 'twin_of': 'h2', 'clean': str(b), 'audio_filepath': str(b)},
                                  {'uid': 't3', 'twin_of': 'h9', 'clean': str(b), 'audio_filepath': str(b)}])
    pairs = tr.load_twin_pairs(str(tmp_path / 'h*.jsonl'), str(tmp_path / 't*.jsonl'))
    assert [(h['uid'], t['uid']) for h, t in pairs] == [('h1', 't1')]


def test_mix_dataset_emits_human_then_twin_without_text(monkeypatch):
    pairs = [({'uid': 'h'}, {'uid': 't'})]
    ds = tr.MixDataset([([{'text': 'climb'}], 1., 'a')], p_concat=0, pairs=pairs, p_human=1.0)
    seen = []
    monkeypatch.setattr(ds, '_one_raw', lambda rng, chans, rows, prev: (seen.append(rows[0].get('uid')) or np.ones(8), rows[0], None))
    it = iter(ds)
    a, b = next(it), next(it)
    assert seen[:2] == ['h', 't']
    assert (a['dom'], b['dom']) == (1, 0) and a['text'] == b['text'] == ''
    ds.p_human = 0.0
    c = next(iter(ds))
    assert 'dom' not in c and c['text'] == 'climb'


def test_pair_skips_unreadable_pairs(monkeypatch):
    ds = tr.MixDataset([([{'text': 'x'}], 1., 'a')], pairs=[({}, {})], p_human=1.0)

    def boom(*args):
        raise OSError('unreadable')
    monkeypatch.setattr(ds, '_one_raw', boom)
    assert ds._pair(np.random.default_rng(0), {}) == []


class _Proc:
    def __call__(self, wavs, sampling_rate, language, return_tensors):
        T = max(len(w) for w in wavs)
        feats = torch.zeros(len(wavs), T, 4)
        att = torch.zeros(len(wavs), T, dtype=torch.long)
        for i, w in enumerate(wavs):
            feats[i, :len(w)] = torch.tensor(np.asarray(w, np.float32))[:, None]
            att[i, :len(w)] = 1
        return {'input_features': feats, 'attention_mask': att, 'prompt_ids': torch.zeros(len(wavs), 1, dtype=torch.long)}


class _Joint(torch.nn.Module):
    def __init__(self, D, V):
        super().__init__()
        self.head = torch.nn.Linear(D, V)
        self.calls = []

    def forward(self, encoder_hidden_states, decoder_hidden_states):
        self.calls.append(encoder_hidden_states.shape[0])
        return self.head(torch.tanh(encoder_hidden_states + decoder_hidden_states))


class _Model(torch.nn.Module):
    def __init__(self, D=6, V=5):
        super().__init__()
        self.config = types.SimpleNamespace(blank_token_id=V - 1)
        self.enc = torch.nn.Linear(4, D)
        self.emb = torch.nn.Embedding(V, D)
        self.joint = _Joint(D, V)

    def get_audio_features(self, input_features, attention_mask, num_lookahead_tokens, prompt_ids):
        return types.SimpleNamespace(pooler_output=self.enc(input_features), attention_mask=attention_mask)

    def decoder(self, ids):
        return self.emb(ids)


class _SP:
    def encode(self, text):
        return [len(w) % 4 for w in text.split()]


def _step(batch, head=None, stats=None):
    torch.manual_seed(123)
    model = _Model()
    loss, n_bad = tr.rnnt_step(model, _Proc(), _SP(), batch, 0, 'cpu', np.random.default_rng(0), specaug=False,
                               max_tok_loss=1e9, adv_head=head, adv_scale=0.5, adv_stats=stats)
    return model, loss, n_bad


def _item(n, text='', **kw):
    return dict(audio=np.linspace(-1, 1, n).astype(np.float32), text=text, lang='en-US', **kw)


def test_rnnt_step_twins_skip_the_joint_and_train_the_adversary():
    torch.manual_seed(0)
    head = tr.EngineHead(6, 8, 2)
    stats = torch.zeros(3)
    batch = [_item(12, 'climb flight level'), _item(10, dom=1), _item(9, dom=0), _item(7, 'roger')]
    model, loss, n_bad = _step(batch, head, stats)
    assert np.isfinite(loss) and n_bad == 0
    assert set(model.joint.calls) == {2}               # only the two ASR rows reach the joint
    assert stats.tolist()[2] == 2                      # only the twins are labelled for the adversary
    assert model.enc.weight.grad is not None and head.classifier[0].weight.grad is not None


def test_rnnt_step_all_twin_batch_runs_adversary_only():
    head = tr.EngineHead(6, 8, 2)
    stats = torch.zeros(3)
    model, loss, n_bad = _step([_item(10, dom=1), _item(9, dom=0)], head, stats)
    assert np.isfinite(loss) and n_bad == 0 and model.joint.calls == []
    assert stats.tolist()[2] == 2 and model.enc.weight.grad is not None


def test_rnnt_step_without_twins_matches_plain_rnnt():
    torch.manual_seed(1)
    batch = [_item(12, 'climb flight level'), _item(7, 'roger')]
    model, loss, _ = _step(batch)
    assert np.isfinite(loss) and set(model.joint.calls) == {2}
    # ATC rows carry no 'dom' and no engine label: an attached human head sees nothing to classify
    stats = torch.zeros(3)
    _, loss2, _ = _step(batch, tr.EngineHead(6, 8, 2), stats)
    assert stats.tolist() == [0, 0, 0]
    assert loss2 == pytest.approx(loss)


def test_rnnt_step_only_twins_without_head_returns_nan():
    model, loss, n_bad = _step([_item(10, dom=1)])
    assert np.isnan(loss) and n_bad == 0


@pytest.mark.parametrize('extra, msg', [
    (['--adv-human', '0.3', '--adv-engine', '0.3'], 'share the adversary head'),
    (['--adv-human', '0.3'], 'needs --human and --twins'),
    (['--adv-human', '0.3', '--human', 'h', '--twins', 't', '--p-human', '1'], '--p-human'),
    (['--adv-human', 'nan'], 'finite'),
])
def test_cli_validation(capsys, extra, msg):
    with pytest.raises(SystemExit):
        tr.main(['--train', 'x', '--out', 'o', *extra])
    assert msg in capsys.readouterr().err


def test_keep_text():
    assert ht.keep_text('the commission has proposed this')
    assert ht.keep_text("we must act, now. it's well-known!")
    assert not ht.keep_text('too short')
    assert not ht.keep_text('numbers like 3.5 percent are out')


def test_twins_dry_run_writes_one_twin_per_clip_and_resumes(tmp_path):
    sf = pytest.importorskip('soundfile')
    pool = tmp_path / 'pool'
    pool.mkdir()
    _write(pool / 'manifest.jsonl', [{'uid': f'hum_en_{i}', 'duration': 1.5, 'vp_text': 'we must act now on this'}
                                     for i in range(3)])
    out = tmp_path / 'tw'
    ht.main(['twins', '--pool', str(pool), '--out', str(out), '--dry-run', '--num', '2'])
    ht.main(['twins', '--pool', str(pool), '--out', str(out), '--dry-run'])
    rows = [json.loads(l) for l in (out / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    assert sorted(r['twin_of'] for r in rows) == ['hum_en_0', 'hum_en_1', 'hum_en_2']
    assert all(r['human'] is False and r['always_fly'] and r['uid'] == 'tw_' + r['twin_of'] for r in rows)
    y, sr = sf.read(rows[0]['clean'])
    assert sr == 16000 and abs(len(y) - 1.5 * sr) < 2
