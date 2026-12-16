"""Offline CPU checks for frame-synchronous RNN-T decoding."""
from itertools import product
from random import Random
from types import SimpleNamespace

import pytest

from asr.lm_decode import BatchDecoder, Decoder, KNLM, run_decode

torch = pytest.importorskip('torch', reason='beam search requires the optional ASR dependencies')
nn = torch.nn
VOCAB, HIDDEN = 12, 16


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(blank_token_id=VOCAB - 1)
        self.decoder = nn.Module()
        self.decoder.embedding = nn.Embedding(VOCAB, HIDDEN)
        self.decoder.lstm = nn.LSTM(HIDDEN, HIDDEN, num_layers=2, batch_first=True)
        self.decoder.decoder_projector = nn.Linear(HIDDEN, VOCAB, bias=False)
        self.joint_sizes = []

    def joint(self, *, decoder_hidden_states, encoder_hidden_states):
        self.joint_sizes.append(len(decoder_hidden_states))
        return encoder_hidden_states + 20 * decoder_hidden_states


@pytest.fixture(scope='module')
def toy():
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(71)
        model = ToyModel().eval()
        hs = [torch.randn(t, VOCAB) * 2 for t in (4, 0, 1, 7, 3)]
        # Include confident non-blanks so equality cannot pass on all-empty transcripts.
        hs[0][:, 2] += 25
        hs[-1][:, 5] += 25
    rng = Random(31)
    lm = KNLM(order=3).fit([rng.choices(range(VOCAB - 1), k=rng.randint(2, 9)) for _ in range(80)])
    return model, hs, lm


@pytest.mark.parametrize('beam,max_sym,lm_weight,len_bonus,blank_bias', product(
    (1, 4), (1, 3), (0.0, 0.3), (0.0, 0.5), (0.0, -0.5)))
def test_batch_matches_single(toy, beam, max_sym, lm_weight, len_bonus, blank_bias):
    model, hs, lm = toy
    kw = dict(lm=lm, beam=beam, max_sym=max_sym, lm_weight=lm_weight, len_bonus=len_bonus,
              blank_bias=blank_bias)
    single = Decoder(model, **kw)
    expected = [single.decode(h) for h in hs]
    assert BatchDecoder(model, **kw).decode_batch(hs) == expected
    if beam == 4 and len_bonus and not lm_weight:
        assert any(expected)


@pytest.mark.parametrize('beam,max_sym,joint_sizes,lstm_sizes', [
    # One utterance takes the blank immediately, two end after the first frame.
    (1, 3, [3, 2, 2, 2, 1, 1, 1, 1], [2, 2, 2, 1, 1, 1]),
    # The first frame has only one blank per utterance, so all four children survive.
    (4, 1, [3, 12, 4, 4], [12, 4]),
])
def test_batch_call_sizes(toy, beam, max_sym, joint_sizes, lstm_sizes):
    model, _, _ = toy
    dec = BatchDecoder(model, beam=beam, max_sym=max_sym, len_bonus=0.5)
    model.joint_sizes.clear()
    sizes = []
    hs = [torch.zeros(t, VOCAB, device='cpu') for t in (2, 1, 1)]
    for h, token in zip(hs, (2, VOCAB - 1, 5)):
        h[:, token] = 100
    with model.decoder.lstm.register_forward_pre_hook(lambda m, args: sizes.append(len(args[0]))):
        assert dec.decode_batch([]) == []
        dec.decode_batch(hs)
    assert model.joint_sizes == joint_sizes
    assert sizes == lstm_sizes


def test_run_decode_chunks_and_preserves_order(toy):
    model, hs, _ = toy
    sp = SimpleNamespace(decode=lambda ids: ' '.join(map(str, ids)))
    single = Decoder(model, beam=4, len_bonus=0.5)
    expected = [sp.decode(single.decode(h)) for h in hs]
    for batch in (0, 1, 2, 8):
        assert run_decode(model, sp, iter(hs), batch=batch, beam=4, len_bonus=0.5) == expected


@pytest.mark.parametrize('beam,ilm_weight', [(1, 0.3), (4, 0.3), (4, 1.0)])
def test_ilme_batch_matches_single_and_changes_scores(toy, beam, ilm_weight):
    model, hs, lm = toy
    kw = dict(lm=lm, beam=beam, max_sym=3, lm_weight=0.3, len_bonus=0.5, ilm_weight=ilm_weight)
    single = Decoder(model, **kw)
    expected = [single.decode(h) for h in hs]
    assert BatchDecoder(model, **kw).decode_batch(hs) == expected
    hyps = single._initial()
    assert hyps[()]['ilm'] == 0.0
