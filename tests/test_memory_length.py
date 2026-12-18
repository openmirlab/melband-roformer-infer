"""Real weights: peak GPU memory of demix_track must not grow with input length (self-skips)."""
import pytest
import torch

from mel_band_roformer import utils
from mel_band_roformer.clean_api import MelBandRoformerSession


def test_peak_gpu_memory_independent_of_length():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    session = MelBandRoformerSession(device="cuda")
    if not session.cache_info().get("cached"):
        pytest.skip("default checkpoint not cached")
    session.load()
    model, config = session._model, session._config
    peaks = []
    gen = torch.Generator().manual_seed(0)
    for seconds in (40, 400):
        mix = (torch.rand(2, seconds * 44100, generator=gen) - 0.5) * 0.2
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        utils.demix_track(config, model, mix, torch.device("cuda"))
        peaks.append(torch.cuda.max_memory_allocated())
    session.close()
    # A whole-track GPU accumulator adds ~64 MB per extra minute even for one stem.
    assert peaks[1] - peaks[0] < 30e6, [p / 1e9 for p in peaks]
    if torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 4090" and torch.__version__ == "2.9.1+cu128":
        # Verified row groups bring the Kim peak from 1.17 GB to 0.84 GB on the recorded stack.
        assert peaks[0] < 1.0e9, peaks[0] / 1e9
