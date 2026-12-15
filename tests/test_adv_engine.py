"""Tiny CPU checks for the optional TTS-engine adversary. No model or audio files required."""
import math

import numpy as np
import pytest

torch = pytest.importorskip('torch', reason='engine adversary requires the optional ASR dependencies')

from asr import train_nemotron as tr


@pytest.mark.parametrize('scale', [0.0, 0.25, 1.5])
def test_gradient_reversal(scale):
    x = torch.tensor([[2., -3.], [1., 0.]], requires_grad=True)
    upstream = torch.tensor([[-2., 1.], [4., 3.]])
    y = tr.GradientReversal.apply(x, scale)
    torch.testing.assert_close(y, x)
    y.backward(upstream)
    torch.testing.assert_close(x.grad, -scale * upstream)


def test_masked_mean_std_ignores_padding_and_handles_constant_frames():
    h = torch.tensor([[[1., 4.], [99., -99.], [5., 4.]],
                      [[3., 2.], [88., 77.], [66., 55.]]], dtype=torch.bfloat16, requires_grad=True)
    mask = torch.tensor([[1, 0, 1], [1, 0, 0]])
    pooled = tr.masked_mean_std(h, mask)
    torch.testing.assert_close(pooled, torch.tensor([[3., 4., 2., 0.], [3., 2., 0., 0.]]))
    pooled.sum().backward()
    assert torch.isfinite(h.grad).all()
    assert torch.count_nonzero(h.grad[~mask.bool()]) == 0


def test_engine_loss_ignores_unlabelled_rows():
    logits = torch.tensor([[1., 2.], [99., -99.], [3., 4.]], requires_grad=True)
    labels = torch.tensor([1, -1, 0])
    loss, stats = tr.engine_loss(logits, labels)
    expected = torch.nn.functional.cross_entropy(logits[[0, 2]], labels[[0, 2]])
    torch.testing.assert_close(loss, expected)
    assert stats.tolist() == pytest.approx([2 * expected.item(), 1, 2])
    loss.backward()
    assert torch.count_nonzero(logits.grad[1]) == 0
    assert torch.count_nonzero(logits.grad[[0, 2]]) > 0


def test_all_ignored_loss_is_differentiable_zero():
    head = tr.EngineHead(2, 4, 3).eval()
    h = torch.ones(2, 3, 2, requires_grad=True)
    logits = head(h, torch.ones(2, 3, dtype=torch.bool), 0.5)
    loss, stats = tr.engine_loss(logits, torch.tensor([-1, -1]))
    assert loss.item() == 0 and stats.tolist() == [0, 0, 0]
    loss.backward()
    for tensor in (h, *head.parameters()):
        assert torch.count_nonzero(tensor.grad) == 0


def test_engine_head_reverses_only_encoder_gradient():
    head = tr.EngineHead(2, 3, 2).eval()
    with torch.no_grad():
        for param in head.parameters():
            param.fill_(0.25)
    h = torch.tensor([[[1., 2.], [3., 4.]]], requires_grad=True)
    mask = torch.ones(1, 2, dtype=torch.bool)
    inputs = (h, *head.parameters())
    normal = torch.autograd.grad(head.classifier(tr.masked_mean_std(h, mask)).sum(), inputs)
    reversed_ = torch.autograd.grad(head(h, mask, 0.4).sum(), inputs)
    assert torch.count_nonzero(normal[0]) > 0
    torch.testing.assert_close(reversed_[0], -0.4 * normal[0])
    for actual, expected in zip(reversed_[1:], normal[1:]):
        torch.testing.assert_close(actual, expected)


def test_adv_ramp():
    def scale(step):
        return tr.adv_lambda(step, steps=100, strength=0.7, warm=0.3)

    assert scale(0) == 0
    assert scale(3) == pytest.approx(0.7 * math.tanh(0.5))
    assert scale(30) == pytest.approx(0.7 * math.tanh(5))
    assert scale(100) == scale(30)
    assert tr.adv_lambda(1, 100, 0.7, 0) == 0.7


def test_mix_dataset_keeps_spec_indices_and_same_source_concat(monkeypatch):
    sources = [([], 1., 'empty'), ([{'text': 'one'}], 1., 'active')]
    ds = tr.MixDataset(sources, p_concat=1, label_engines=True)
    monkeypatch.setattr(ds, '_one_raw', lambda rng, chans, rows, prev: (np.zeros(8), rows[0], None))
    item = next(iter(ds))
    assert len(item['text'].split()) >= 2
    assert item['engine'] == 1
    ds.label_engines = False
    assert 'engine' not in next(iter(ds))


def test_mixed_concat_is_ignored(monkeypatch):
    ds = tr.MixDataset([([{}], 1., 'a'), ([{}], 1., 'b')], p_concat=1, label_engines=True)
    engines = iter([0, 1, 0, 0])
    monkeypatch.setattr(ds, '_one', lambda *args: (np.zeros(8), {'text': 'one'}, next(engines)))
    assert next(iter(ds))['engine'] == -1


@pytest.mark.parametrize('text, crosstalk, previous, expected', [
    ('', False, 0, -1), ('one', True, 1, -1), ('one', True, -1, -1),
    ('one', True, 0, 0), ('one', False, 1, 0),
])
def test_noise_and_crosstalk_labels(monkeypatch, text, crosstalk, previous, expected):
    ds = tr.MixDataset([([{}], 1., 'a')], label_engines=True)
    monkeypatch.setattr(ds, '_one_raw', lambda *args: (np.zeros(8), {'text': text}, {'crosstalk': crosstalk}))
    _, _, engine = ds._one(None, {}, 0, np.zeros(8), previous)
    assert engine == expected
