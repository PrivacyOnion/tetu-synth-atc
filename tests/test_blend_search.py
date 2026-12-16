import os
import sys

import pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'asr'))
import blend_search as B  # noqa: E402


def test_zone_of():
    assert B.zone_of('encoder.subsampling.conv.0.weight') == 'sub'
    assert B.zone_of('encoder.layers.0.feed_forward1.w') == 'low'
    assert B.zone_of('encoder.layers.7.attn.q.weight') == 'low'
    assert B.zone_of('encoder.layers.8.attn.q.weight') == 'mid'
    assert B.zone_of('encoder.layers.15.attn.q.weight') == 'mid'
    assert B.zone_of('encoder.layers.16.attn.q.weight') == 'high'
    assert B.zone_of('encoder.layers.23.norm_out.weight') == 'high'
    assert B.zone_of('encoder_projector.weight') == 'rest'
    assert B.zone_of('decoder.lstm.weight_ih_l0') == 'rest'


def test_parse_grid_product_and_defaults():
    g = B.parse_grid('low=0.3,0.5;high=0.85,1.0')
    assert len(g) == 4
    assert all(c['sub'] == 1.0 and c['mid'] == 1.0 and c['rest'] == 1.0 for c in g)
    assert {(c['low'], c['high']) for c in g} == {(0.3, 0.85), (0.3, 1.0), (0.5, 0.85), (0.5, 1.0)}
    with pytest.raises(ValueError):
        B.parse_grid('bottom=0.5')


def test_blend_state_per_zone():
    ft = {'encoder.layers.0.w': torch.ones(2, 2), 'encoder.layers.20.w': torch.ones(2, 2),
          'joint.head.weight': torch.ones(3), 'steps': torch.tensor([5]), 'only_ft': torch.ones(1)}
    ref = {'encoder.layers.0.w': torch.zeros(2, 2), 'encoder.layers.20.w': torch.zeros(2, 2),
           'joint.head.weight': torch.zeros(3), 'steps': torch.tensor([0])}
    out = B.blend_state(ft, ref, dict(sub=1.0, low=0.25, mid=1.0, high=1.0, rest=0.5))
    assert torch.allclose(out['encoder.layers.0.w'], torch.full((2, 2), 0.25))
    assert out['encoder.layers.20.w'] is ft['encoder.layers.20.w']          # share 1.0: untouched
    assert torch.allclose(out['joint.head.weight'], torch.full((3,), 0.5))
    assert torch.equal(out['steps'], torch.tensor([5]))                        # integer tensors are copied
    assert out['only_ft'] is ft['only_ft']


def test_blend_state_shape_mismatch_keeps_ft():
    ft = {'encoder.layers.0.w': torch.ones(2, 2)}
    ref = {'encoder.layers.0.w': torch.zeros(3)}
    out = B.blend_state(ft, ref, dict(sub=1, low=0.5, mid=1, high=1, rest=1))
    assert out['encoder.layers.0.w'] is ft['encoder.layers.0.w']


def test_check_keys_rejects_prefix_mismatch_and_unknown():
    ft = {f'encoder.layers.{i}.w': torch.ones(2) for i in range(24)}
    ref_ok = {k: torch.zeros(2) for k in ft}
    per = B.check_keys(ft, ref_ok, set(ft))
    assert per['low'] == 8 and per['mid'] == 8 and per['high'] == 8
    with pytest.raises(RuntimeError, match='matches only'):
        B.check_keys(ft, {'model.' + k: v for k, v in ref_ok.items()}, set(ft))
    with pytest.raises(RuntimeError, match='unknown'):
        B.check_keys(ft, ref_ok, set(list(ft)[:-1]))
