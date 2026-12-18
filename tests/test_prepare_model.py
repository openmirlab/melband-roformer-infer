"""prepare_model_for_inference: frozen parameters and fp16 Linear storage on CUDA, norms stay fp32."""
import pytest
import torch
from torch import nn

from mel_band_roformer.utils import prepare_model_for_inference


class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(4))

    def forward(self, x):
        return x * self.gamma


def _model():
    return nn.Sequential(nn.Linear(4, 4), Norm(), nn.Linear(4, 2))


def test_cpu_only_freezes():
    m = prepare_model_for_inference(_model(), "cpu")
    assert not m.training and not any(p.requires_grad for p in m.parameters())
    assert all(p.dtype == torch.float32 for p in m.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_stores_linear_weights_fp16_and_keeps_norms_fp32():
    m = prepare_model_for_inference(_model().cuda(), "cuda")
    assert m[0].weight.dtype == torch.float16 and m[1].gamma.dtype == torch.float32
    x = torch.randn(3, 4, device="cuda")
    ref = _model().cuda()
    ref.load_state_dict({k: v.float() for k, v in m.state_dict().items()})
    with torch.autocast("cuda"):
        assert torch.equal(m(x), ref(x))
