"""skip_connection: config key reaches the model and changes the forward as upstream MSST defines."""
import torch
from ml_collections import ConfigDict

from mel_band_roformer import utils

CFG = {"model": {"dim": 16, "depth": 3, "num_stems": 2, "num_bands": 8, "dim_head": 8, "heads": 2,
                 "stft_n_fft": 256, "stft_hop_length": 64, "stft_win_length": 256, "sample_rate": 44100,
                 "mask_estimator_depth": 1, "stereo": True, "skip_connection": True}}


def test_config_key_is_not_dropped():
    model = utils.get_model_from_config("mel_band_roformer", ConfigDict(CFG))
    assert model.skip_connection is True


def test_skip_connection_changes_the_forward():
    torch.manual_seed(0)
    model = utils.get_model_from_config("mel_band_roformer", ConfigDict(CFG)).eval()
    for p in model.parameters():
        p.data.normal_(0, 0.05)
    x = torch.randn(1, 2, 4096)
    with torch.no_grad():
        on = model(x)
        model.skip_connection = False
        off = model(x)
    assert on.shape == off.shape and not torch.allclose(on, off)
