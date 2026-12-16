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
