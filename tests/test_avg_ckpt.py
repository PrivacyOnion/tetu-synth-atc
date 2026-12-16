import os
import sys

import pytest

torch = pytest.importorskip('torch')
st = pytest.importorskip('safetensors.torch')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'asr'))
import avg_ckpt  # noqa: E402


def test_average_uniform_and_int_buffers(tmp_path):
    dirs = []
    for i, val in enumerate((1.0, 3.0)):
        d = tmp_path / f'c{i}'
        d.mkdir()
        st.save_file({'w': torch.full((2,), val, dtype=torch.bfloat16),
                      'n': torch.tensor([i + 5])}, str(d / 'model.safetensors'))
        (d / 'config.json').write_text('{}')
        dirs.append(str(d))
    out = avg_ckpt.average(dirs)['model.safetensors']
    assert out['w'].dtype == torch.bfloat16
    assert torch.allclose(out['w'].float(), torch.full((2,), 2.0))
    assert out['n'].item() == 5
    w = avg_ckpt.average(dirs, [3, 1])['model.safetensors']['w']
    assert torch.allclose(w.float(), torch.full((2,), 1.5))


def test_rules_override_per_key(tmp_path):
    dirs = []
    for i, val in enumerate((1.0, 3.0)):
        d = tmp_path / f'r{i}'
        d.mkdir()
        st.save_file({'encoder.layers.0.w': torch.full((2,), val), 'encoder.layers.12.w': torch.full((2,), val)},
                     str(d / 'model.safetensors'))
        dirs.append(str(d))
    rules = avg_ckpt.parse_rules(r'layers\.([0-7])\.=0.5')
    out = avg_ckpt.average(dirs, [9, 1], rules)['model.safetensors']
    assert torch.allclose(out['encoder.layers.0.w'], torch.full((2,), 2.0))
    assert torch.allclose(out['encoder.layers.12.w'], torch.full((2,), 1.2))
