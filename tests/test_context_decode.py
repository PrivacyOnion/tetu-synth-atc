"""Offline CPU checks for conversation-context biasing."""
import math

import pytest

from asr.context_decode import ContextBias, conversations, parse_id, previous

IDS = ['uwb-atcc_TWR-34720N_001179_001375_PI', 'uwb-atcc_TWR-34720N_002001_002559_AT', 'uwb-atcc_ACC-1_000100_000200_AT',
       'uwb-atcc_TWR-34720N_001666_001952_AT', 'atco2_test-set-1h_LSGS_SION_Tower_118_3MHz_20210503_082715-A__000005-000540',
       'atco2_test-set-1h_LSGS_SION_Tower_118_3MHz_20210503_082715-B__000600-000700']


def test_parse_id_and_order():
    assert parse_id(IDS[0]) == ('uwb-atcc_TWR-34720N', 11.79, 13.75, 'PI')
    assert parse_id(IDS[4])[1:] == (0.05, 5.4, '')
    assert sorted(conversations(IDS)) == [[0, 3, 1], [2], [4, 5]]      # speakers -A and -B share a recording


def test_previous_is_causal_and_bounded():
    conv = [0, 3, 1]
    assert previous(IDS, conv, 0, 30, 4) == []
    assert previous(IDS, conv, 2, 30, 4) == [0, 3]
    assert previous(IDS, conv, 2, 30, 1) == [3]
    assert previous(IDS, conv, 2, 1.0, 4) == [3]                       # clip 0 ended 6 s earlier


def test_bias_prefers_context_and_bounds_the_penalty():
    b = ContextBias([[1, 2, 3, 4]], weight=1.0, lam=0.5, order=4)
    assert b.score((9, 1, 2), 3) > 0
    assert math.log(0.5) <= b.score((9, 1, 2), 7) < 0                  # a different readback stays possible
    assert b.score((), 1) == 0.0 and b.score((9,), 1) == 0.0           # no matching history: no effect
    assert b.score((1, 2), 3) > b.score((8, 2), 3)                     # longer match, stronger evidence
    assert ContextBias([], weight=1.0).score((1, 2), 3) == 0.0


def test_decoder_follows_context_only_when_audio_is_ambiguous():
    torch = pytest.importorskip('torch')
    from asr.lm_decode import BatchDecoder, Decoder
    from test_beam import VOCAB, ToyModel
    torch.manual_seed(0)
    model = ToyModel().eval()
    model.joint = lambda *, decoder_hidden_states, encoder_hidden_states: encoder_hidden_states.expand(len(decoder_hidden_states), -1)
    h = torch.full((4, VOCAB), -20.0)
    for t, w in enumerate((1, 2, 3)):
        h[t, w] = 8.0
    h[2, 5] = 8.4                                                      # token 5 slightly ahead of token 3
    h[3, VOCAB - 1] = 8.0
    # max_sym=1: each frame may emit once, then must pay a blank
    h[:3, VOCAB - 1] = 2.0
    ctx = ContextBias([[1, 2, 3]], weight=1.0, lam=0.5)
    kw = dict(beam=4, max_sym=1, len_bonus=8.0)
    assert Decoder(model, **kw).decode(h) == [1, 2, 5]
    assert Decoder(model, **kw).decode(h, ctx) == [1, 2, 3]
    assert BatchDecoder(model, **kw).decode_batch([h, h], [None, ctx]) == [[1, 2, 5], [1, 2, 3]]
    h[2, 5] = 30.0                                                     # clear audio wins over the context
    assert Decoder(model, **kw).decode(h, ctx) == [1, 2, 5]
