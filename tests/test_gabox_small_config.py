"""The bundled Gabox small config fixes upstream's mis-indented inference block."""
from pathlib import Path

import yaml

import mel_band_roformer

FIXED = Path(mel_band_roformer.__file__).parent / "configs" / "config_karaoke_small_gabox_fixed.yaml"


def test_inference_block_is_top_level():
    cfg = yaml.safe_load(FIXED.read_text())
    assert cfg["inference"] == {"batch_size": 6, "dim_t": 1101, "num_overlap": 1}
    assert "inference" not in cfg["training"] and "num_overlap" not in cfg["training"]
    assert cfg["audio"]["chunk_size"] == 352800


def test_registry_points_both_small_models_at_the_fixed_config():
    from mel_band_roformer.model_registry import MODEL_REGISTRY
    for slug in ("roformer-model-melband-roformer-exp-small-inst-by-gabox",
                 "roformer-model-melband-roformer-small-karaoke-gaboxaufr-by-gabox"):
        assert MODEL_REGISTRY.get(slug).config == FIXED.name
