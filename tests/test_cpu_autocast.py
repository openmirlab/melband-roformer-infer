"""demix_track on CPU must not enter CUDA autocast (it changed nothing but emitted a warning)."""
import warnings

import torch
from ml_collections import ConfigDict
from torch import nn

from mel_band_roformer import utils


class _Fake(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return torch.tanh(x)


def test_cpu_demix_emits_no_autocast_warning(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)   # a CPU-only machine
    config = ConfigDict({"inference": {"chunk_size": 1000, "num_overlap": 2},
                         "training": {"instruments": ["vocals", "other"], "target_instrument": "vocals"}})
    mix = torch.sin(torch.arange(2 * 3500, dtype=torch.float32).reshape(2, 3500) * 0.01)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out, _ = utils.demix_track(config, _Fake(), mix, "cpu")
    assert not [w for w in caught if "CUDA is not available" in str(w.message)]
    assert out["vocals"].shape == (2, 3500)
