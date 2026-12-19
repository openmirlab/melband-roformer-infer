"""zero_dc: opt-in config key that zeroes the DC bin before the inverse STFT, as upstream MSST does."""
import torch
from ml_collections import ConfigDict

from mel_band_roformer import utils

MODEL = {"dim": 16, "depth": 1, "num_stems": 1, "num_bands": 8, "dim_head": 8, "heads": 2,
         "stft_n_fft": 256, "stft_hop_length": 64, "stft_win_length": 256, "sample_rate": 44100,
         "mask_estimator_depth": 1, "stereo": True}


def _model(**extra):
    torch.manual_seed(0)
    model = utils.get_model_from_config("mel_band_roformer", ConfigDict({"model": {**MODEL, **extra}})).eval()
    for p in model.parameters():
        p.data.normal_(0, 0.05)
    return model


def test_default_is_off():
    assert _model().zero_dc is False


def test_config_key_is_not_dropped():
    assert _model(zero_dc=True).zero_dc is True


def test_zero_dc_zeroes_only_the_dc_bin_fed_to_istft(monkeypatch):
    seen = []
    real_istft = torch.istft

    def spy(spec, *args, **kwargs):
        seen.append(spec.clone())
        return real_istft(spec, *args, **kwargs)

    monkeypatch.setattr(torch, "istft", spy)
    model = _model()
    x = torch.randn(1, 2, 8192) + 0.5  # strong DC offset
    with torch.no_grad():
        off = model(x)
        model.zero_dc = True
        on = model(x)
    spec_off, spec_on = seen
    assert spec_off[:, 0].abs().max() > 0
    assert torch.count_nonzero(spec_on[:, 0]) == 0
    assert torch.equal(spec_on[:, 1:], spec_off[:, 1:])
    assert on.shape == off.shape and not torch.equal(on, off)
