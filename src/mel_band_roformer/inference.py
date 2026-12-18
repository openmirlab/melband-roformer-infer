"""CLI entry point for Mel-Band Roformer inference -- folder-batch separation, chunked overlap-add.

Weights auto-resolve: when --model_path/--config_path are omitted, the requested
registry model (default: the recommended Kim vocals model) is looked up in the
models dir ($MELBAND_ROFORMER_MODELS_PATH > ~/.cache/melband-roformer-infer >
legacy ./models) and downloaded sha256-verified on first use via
download.ensure_model_assets -- explicit paths always win and skip all of that.
run_folder() owns folder iteration, stem naming, instrumental derivation, and the
chunked Torch inference itself (via utils.demix_track) in one place, and returns
the JSON-serializable manifest of the files it actually wrote, so Python callers
can consume exact output paths without guessing from model defaults or filename
conventions, while the CLI keeps its prior behavior by ignoring that return value.
Training configs sometimes embed `!!python/tuple` YAML tags; SafeLoaderWithTuple
downgrades those to plain lists so `yaml.load` never has to execute an arbitrary
Python-object constructor, and utils.get_model_from_config converts the needed
params back to tuples afterward. `_resolve_device`/`_select_device` resolve
`None`/""/"auto" to cuda-else-cpu (legacy behaviour) and accept explicit `cpu`,
`cuda`, and `cuda:N`, raising on an explicitly requested accelerator that is
unavailable, and on any other device string (including `mps`, which this
package does not support), rather than silently downgrading or misinterpreting it.

Reads: .utils (demix_track, get_model_from_config, load_checkpoint_state, prepare_model_for_inference),
.download (ensure_model_assets), .model_registry (DEFAULT_MODEL), yaml,
ml_collections, torch
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Iterable, TypedDict

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import yaml
from ml_collections import ConfigDict
from tqdm import tqdm

from .download import ensure_model_assets
from .model_registry import DEFAULT_MODEL
from .utils import demix_track, get_model_from_config, load_checkpoint_state, prepare_model_for_inference


class SafeLoaderWithTuple(yaml.SafeLoader):
    """YAML loader that treats !!python/tuple as a list (which utils.py converts to tuple)."""
    pass


def _tuple_constructor(loader, node):
    """Convert !!python/tuple to a list; utils.py will convert to tuple later."""
    return loader.construct_sequence(node)


SafeLoaderWithTuple.add_constructor('tag:yaml.org,2002:python/tuple', _tuple_constructor)


def _ensure_wav_inputs(input_folder: Path) -> list[Path]:
    if not input_folder.exists():
        raise FileNotFoundError(f"Input folder not found: {input_folder}")
    wav_files = sorted(input_folder.glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found in {input_folder}")
    return wav_files


def _resolve_output_dir(store_dir: Path) -> Path:
    store_dir.mkdir(parents=True, exist_ok=True)
    return store_dir


def _format_iterable(paths: Iterable[Path], verbose: bool) -> Iterable[Path]:
    return tqdm(paths, desc="Tracks", unit="track") if not verbose else paths


class OutputManifestEntry(TypedDict):
    """JSON-serializable record of one file written by run_folder()."""

    input_path: str
    track_id: str
    output_id: str
    output_path: str


OutputManifest = list[OutputManifestEntry]

# Single source of truth mapping an `output_format` value to the file suffix and
# soundfile `subtype` that produce it. FLAC has no float subtype (PCM-only container),
# which is why "flac16" maps to PCM_16 rather than a float subtype -- an expected
# limitation of the format, not a gap in this mapping.
_OUTPUT_FORMAT_SPECS: dict[str, tuple[str, str]] = {
    "wav_float32": (".wav", "FLOAT"),
    "wav_s16": (".wav", "PCM_16"),
    "flac16": (".flac", "PCM_16"),
}


def _resolve_output_format(output_format: str) -> tuple[str, str]:
    """Return (file_suffix, soundfile_subtype) for a declared `output_format` value."""
    try:
        return _OUTPUT_FORMAT_SPECS[output_format]
    except KeyError:
        raise ValueError(
            f"unsupported output_format: {output_format!r} "
            f"(expected one of {sorted(_OUTPUT_FORMAT_SPECS)})"
        ) from None


def _resolve_output_ids(config: ConfigDict) -> list[str]:
    instruments = [str(instr) for instr in config.training.instruments]
    target_instrument = getattr(config.training, "target_instrument", None)
    if target_instrument is not None:
        return [str(target_instrument)]
    return instruments


def _resolve_residual_output_id(config: ConfigDict) -> str | None:
    target_instrument = getattr(config.training, "target_instrument", None)
    instruments = [str(instr) for instr in config.training.instruments]
    if target_instrument is None:
        if len(instruments) == 1 and instruments[0].lower() == "vocals":
            return "instrumental"
        return None

    target = str(target_instrument)
    complements = [instr for instr in instruments if instr.lower() != target.lower()]

    if complements:
        complement = complements[0]
        if target.lower() == "vocals" and complement.lower() == "other":
            return "instrumental"
        return complement

    if target.lower() == "vocals":
        return "instrumental"

    return None


def _record_written_output(
    manifest: OutputManifest,
    *,
    input_path: Path,
    output_id: str,
    output_path: Path,
) -> None:
    manifest.append(
        {
            "input_path": str(input_path),
            "track_id": input_path.stem,
            "output_id": output_id,
            "output_path": str(output_path),
        }
    )


def run_folder(
    model, args, config, device, verbose: bool = False, output_format: str = "wav_float32"
) -> OutputManifest:
    """Separate every WAV in a folder with the shipped Torch model. Signature unchanged.

    Owns folder iteration, stem naming, instrumental derivation, the manifest, and
    the chunked Torch inference itself (via utils.demix_track) in one place --
    everything a stem's filename, the derived residual stem, and the returned
    manifest depend on is decided here, once. `output_format` controls the
    written suffix/subtype via `_OUTPUT_FORMAT_SPECS`.
    """
    start_time = time.time()
    suffix, subtype = _resolve_output_format(output_format)

    model.eval()

    input_folder = Path(args.input_folder).expanduser()
    store_dir = _resolve_output_dir(Path(args.store_dir).expanduser())
    all_mixtures_path = _ensure_wav_inputs(input_folder)
    total_tracks = len(all_mixtures_path)
    print(f"Total tracks found: {total_tracks}")

    instruments = _resolve_output_ids(config)

    iterable = _format_iterable(all_mixtures_path, verbose)
    manifest: OutputManifest = []
    first_chunk_time = None

    for track_number, path in enumerate(iterable, 1):
        print(f"\nProcessing track {track_number}/{total_tracks}: {path.name}")

        mix, sr = sf.read(path)
        original_mix = mix          # the decoded file as read; reused for the residual below
        original_mono = False
        if len(mix.shape) == 1:
            original_mono = True
            mix = np.stack([mix, mix], axis=-1)

        mixture = torch.tensor(mix.T, dtype=torch.float32)

        if first_chunk_time is not None:
            total_length = mixture.shape[1]
            step = config.inference.chunk_size // config.inference.num_overlap
            num_chunks = (total_length + step - 1) // step
            estimated_total_time = first_chunk_time * num_chunks
            print(f"Estimated total processing time for this track: {estimated_total_time:.2f} seconds")
            sys.stdout.write(f"Estimated time remaining: {estimated_total_time:.2f} seconds\r")
            sys.stdout.flush()

        res, first_chunk_time = demix_track(config, model, mixture, device, first_chunk_time)

        for instr in instruments:
            vocals_output = res[instr].T
            if original_mono:
                vocals_output = vocals_output[:, 0]

            vocals_path = store_dir / f"{path.stem}_{instr}{suffix}"
            sf.write(vocals_path, vocals_output, sr, subtype=subtype)
            _record_written_output(
                manifest,
                input_path=path,
                output_id=instr,
                output_path=vocals_path,
            )

        residual_output_id = _resolve_residual_output_id(config)
        if residual_output_id and instruments:
            vocals_output = res[instruments[0]].T
            if original_mono:
                vocals_output = vocals_output[:, 0]

            instrumental = original_mix - vocals_output

            instrumental_path = store_dir / f"{path.stem}_{residual_output_id}{suffix}"
            sf.write(instrumental_path, instrumental, sr, subtype=subtype)
            _record_written_output(
                manifest,
                input_path=path,
                output_id=residual_output_id,
                output_path=instrumental_path,
            )

    time.sleep(1)
    print("Elapsed time: {:.2f} sec".format(time.time() - start_time))
    return manifest


def proc_folder(args):
    parser = argparse.ArgumentParser(description="Mel-Band Roformer inference runner")
    parser.add_argument("--model_type", type=str, default="mel_band_roformer")
    parser.add_argument("--config_path", type=Path, default=None,
                        help="path to config yaml file (omit to auto-resolve from --model)")
    parser.add_argument("--model_path", type=Path, default=None,
                        help="path to the .ckpt weights (omit to auto-resolve from --model)")
    parser.add_argument("--model", type=str, default=None,
                        help="registry model slug/name to auto-resolve when paths are omitted "
                             f"(default: {DEFAULT_MODEL})")
    parser.add_argument("--models_dir", type=Path, default=None,
                        help="directory holding downloaded model assets "
                             "(default: $MELBAND_ROFORMER_MODELS_PATH or ~/.cache/melband-roformer-infer; "
                             "a legacy ./models directory is also searched)")
    parser.add_argument("--input_folder", type=Path, required=True, help="folder with songs to process")
    parser.add_argument("--store_dir", type=Path, default=Path("outputs"), help="path to store model outputs")
    parser.add_argument("--device", type=str, default=None, help="torch device string, defaults to auto")
    parser.add_argument("--device_ids", nargs='+', type=int, help='optional list of gpu ids for DataParallel')
    if args is None:
        args = parser.parse_args()
    elif isinstance(args, argparse.Namespace):
        # Already parsed, use as is
        pass
    else:
        args = parser.parse_args(args)

    _resolve_model_assets(args, parser)

    torch.backends.cudnn.benchmark = True

    with open(args.config_path) as f:
        config = ConfigDict(yaml.load(f, Loader=SafeLoaderWithTuple))

    model = get_model_from_config(args.model_type, config)
    print(f"Using model weights: {args.model_path}")
    model.load_state_dict(load_checkpoint_state(args.model_path, map_location=torch.device("cpu")))

    device = _select_device(args)

    if args.device_ids:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for --device_ids usage")
        model = nn.DataParallel(prepare_model_for_inference(model.to(device), device),
                                device_ids=args.device_ids).to(device)
    else:
        model = prepare_model_for_inference(model.to(device), device)

    return run_folder(model, args, config, device, verbose=False)


def _resolve_model_assets(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Fill in args.model_path/args.config_path, auto-downloading when both are omitted."""
    model_path = getattr(args, "model_path", None)
    config_path = getattr(args, "config_path", None)
    if (model_path is None) != (config_path is None):
        parser.error("--model_path and --config_path must be given together "
                     "(or both omitted to auto-resolve)")
    if model_path is not None:
        if getattr(args, "model", None):
            parser.error("--model selects a registry model to auto-resolve; "
                         "it cannot be combined with explicit --model_path/--config_path")
        return
    model_key = getattr(args, "model", None) or DEFAULT_MODEL
    args.model_path, args.config_path = ensure_model_assets(
        model_key, models_dir=getattr(args, "models_dir", None)
    )
    args.model = model_key


def _resolve_device(device: str | torch.device | None) -> torch.device:
    """Resolve legacy auto selection and validate explicit device requests.

    Supported devices are `cpu`, `cuda`, and `cuda:N` (plus `None`/""/"auto",
    which mean cuda-else-cpu). Any other device string -- including `mps` --
    raises `ValueError`: this package has no Apple Silicon / MPS support.
    """
    if device is None or device == "" or device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        print("CUDA is not available. Falling back to CPU. This will be slow.")
        return torch.device("cpu")

    resolved = torch.device(device)
    if resolved.type == "cpu" and resolved.index is None:
        return resolved
    if resolved.type != "cuda":
        raise ValueError(f"device must be None, 'auto', 'cpu', 'cuda', or 'cuda:N'; got {device!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was explicitly requested but is not available")
    if resolved.index is not None and resolved.index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device index {resolved.index} is not available")
    return resolved


def _select_device(args: argparse.Namespace) -> torch.device:
    return _resolve_device(args.device)


def main():
    """Main entry point for the mel-band-roformer inference script."""
    proc_folder(None)


if __name__ == "__main__":
    main()
