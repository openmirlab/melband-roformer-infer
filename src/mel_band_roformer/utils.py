"""Model construction from config + chunked windowed inference (overlap-add demixing).

get_model_from_config filters a raw training-config dict down to `valid_params` --
the keys MelBandRoformer's constructor actually accepts -- and drops the rest instead
of letting an unknown key blow up as a TypeError; training configs (and especially
community-authored ones) carry extra fields MelBandRoformer doesn't take. It also
converts the list-typed `multi_stft_resolutions_window_sizes` param back to the tuple
the type hints require -- yaml always produces a list, never a tuple. demix_track
splits long mixtures into overlapping chunks, applies a linear fade-in/out window per
chunk to avoid audible seams at chunk boundaries, and normalizes the result by the
accumulated window weight -- this is what lets inference run on audio far longer than
a single forward pass could hold in memory. Its chunk_size lookup falls back from the
`inference` config section to the `audio` section, since some config schema variants
only declare it there. load_checkpoint_state centralizes checkpoint loading (both
inference.py and clean_api.py use it) so a future compatibility tweak has one home.

Reads: .mel_band_roformer.MelBandRoformer, torch, contextlib.nullcontext
"""

import time
from contextlib import nullcontext

import numpy as np
import torch
import sys
import torch.nn as nn


def load_checkpoint_state(path, *, map_location="cpu"):
    """Load a MelBandRoformer checkpoint. Thin wrapper so both backends and the
    CLI share one loading path."""
    return torch.load(path, map_location=map_location)


def get_model_from_config(model_type, config):
    if model_type == 'mel_band_roformer':
        from . import MelBandRoformer
        model_config = dict(config.model)

        # Convert list to tuple for parameters that require tuple type hints
        if 'multi_stft_resolutions_window_sizes' in model_config:
            model_config['multi_stft_resolutions_window_sizes'] = tuple(
                model_config['multi_stft_resolutions_window_sizes']
            )

        # Filter out parameters not accepted by MelBandRoformer
        valid_params = {
            'dim', 'depth', 'stereo', 'num_stems', 'time_transformer_depth',
            'freq_transformer_depth', 'num_bands', 'dim_head', 'heads',
            'attn_dropout', 'ff_dropout', 'flash_attn', 'dim_freqs_in',
            'sample_rate', 'stft_n_fft', 'stft_hop_length', 'stft_win_length',
            'stft_normalized', 'stft_window_fn', 'mask_estimator_depth',
            'multi_stft_resolution_loss_weight', 'multi_stft_resolutions_window_sizes',
            'multi_stft_hop_size', 'multi_stft_normalized', 'multi_stft_window_fn',
            'match_input_audio_length', 'mlp_expansion_factor', 'skip_connection',
            'zero_dc',
        }
        model_config = {k: v for k, v in model_config.items() if k in valid_params}

        model = MelBandRoformer(
            **model_config
        )
    else:
        print('Unknown model: {}'.format(model_type))
        model = None

    return model


def get_windowing_array(window_size, fade_size, device):
    fadein = torch.linspace(0, 1, fade_size)
    fadeout = torch.linspace(1, 0, fade_size)
    window = torch.ones(window_size)
    window[-fade_size:] *= fadeout
    window[:fade_size] *= fadein
    return window.to(device)

# Row groups per Transformer input shape (rows, sequence, dim). Rows of a Transformer call are
# independent (attention and feed-forward never mix them), so running them in groups is exact
# math; whether it is also bit-exact depends on the kernels chosen for each group shape, so only
# counts measured to give identical outputs are listed. Measured on RTX 4090, torch 2.9.1+cu128
# (issue 5); other stacks run the same arithmetic but were not compared bit for bit.
# Unlisted shapes run ungrouped, exactly as before (e.g. chunk_size 485100 had no exact count).
VERIFIED_ROW_GROUPS = {
    (60, 801, 384): 5,    # chunk 352800, dim 384 (Kim vocals, voc-fv4): time transformer
    (801, 60, 384): 3,    # same models: frequency transformer
    (60, 1201, 512): 6,   # chunk 529200, dim 512 (big-beta-6): time transformer
    (1201, 60, 512): 9,   # same model: frequency transformer
}


def _row_grouped(transformer):
    """Instance forward for a Transformer that runs verified shapes in row groups."""
    original = transformer.forward

    def forward(x):
        groups = VERIFIED_ROW_GROUPS.get(tuple(x.shape))
        if not groups:
            return original(x)
        outs = []
        for rows in torch.arange(x.shape[0]).chunk(groups):
            a, b = int(rows[0]), int(rows[-1]) + 1
            outs.append(original(x[a:b]))
        return torch.cat(outs)
    return forward


def _apply_row_groups(model):
    from .mel_band_roformer import Transformer
    for module in model.modules():
        if isinstance(module, Transformer) and "forward" not in module.__dict__:
            module.forward = _row_grouped(module)


def prepare_model_for_inference(model, device):
    """Eval mode, frozen parameters and, on CUDA, verified row groups and fp16 Linear storage.

    demix_track runs the model under CUDA fp16 autocast, which casts every Linear weight
    to fp16 before use anyway; storing them in fp16 gives identical results with half the
    weight memory, and frozen parameters stop autocast from caching extra cast copies.
    Norm scales and other parameters stay fp32."""
    model.eval().requires_grad_(False)
    if torch.device(device).type != "cuda":
        return model
    _apply_row_groups(model)
    for module in model.modules():
        if isinstance(module, nn.Linear):
            module.to(torch.float16)
    return model


def demix_track(config, model, mix, device, first_chunk_time=None):
    # chunk_size can be in inference or audio section depending on config version
    if hasattr(config.inference, 'chunk_size'):
        C = config.inference.chunk_size
    elif hasattr(config, 'audio') and hasattr(config.audio, 'chunk_size'):
        C = config.audio.chunk_size
    else:
        C = 588800  # default chunk size
    N = config.inference.num_overlap
    step = C // N
    fade_size = C // 10
    border = C - step

    if mix.shape[1] > 2 * border and border > 0:
        mix = nn.functional.pad(mix, (border, border), mode='reflect')

    windowing_array = get_windowing_array(C, fade_size, device)

    # Autocast only on CUDA: entering CUDA autocast for a CPU run changed nothing but warned.
    autocast = torch.autocast(device_type="cuda") if torch.device(device).type == "cuda" else nullcontext()
    with autocast:
        with torch.no_grad():
            if config.training.target_instrument is not None:
                req_shape = (1, ) + tuple(mix.shape)
            else:
                req_shape = (len(config.training.instruments),) + tuple(mix.shape)

            # Whole-track tensors stay on the CPU, so GPU memory no longer grows with input
            # length; only the current chunk and its weighted output visit the device. The
            # weighted product is still computed on the device and the fp32 additions and the
            # final division are IEEE-exact on either device, so outputs are unchanged.
            mix = mix.cpu()
            result = torch.zeros(req_shape, dtype=torch.float32)
            counter = torch.zeros(mix.shape[-1], dtype=torch.float32)   # identical for every stem and channel

            i = 0
            total_length = mix.shape[1]
            num_chunks = (total_length + step - 1) // step

            if first_chunk_time is None:
                first_chunk = True
            else:
                first_chunk = False

            while i < total_length:
                part = mix[:, i:i + C]
                length = part.shape[-1]
                if length < C:
                    if length > C // 2 + 1:
                        part = nn.functional.pad(input=part, pad=(0, C - length), mode='reflect')
                    else:
                        part = nn.functional.pad(input=part, pad=(0, C - length, 0, 0), mode='constant', value=0)

                if first_chunk and i == 0:
                    chunk_start_time = time.time()

                x = model(part.unsqueeze(0).to(device))[0]

                window = windowing_array.clone()
                if i == 0:
                    window[:fade_size] = 1
                elif i + C >= total_length:
                    window[-fade_size:] = 1

                result[..., i:i+length] += (x[..., :length] * window[..., :length]).cpu()
                counter[i:i+length] += window[:length].cpu()
                i += step

                if first_chunk and i == step:
                    chunk_time = time.time() - chunk_start_time
                    first_chunk_time = chunk_time
                    estimated_total_time = chunk_time * num_chunks
                    print(f"Estimated total processing time for this track: {estimated_total_time:.2f} seconds")
                    first_chunk = False

                if first_chunk_time is not None and i > step:
                    chunks_processed = i // step
                    time_remaining = first_chunk_time * (num_chunks - chunks_processed)
                    sys.stdout.write(f"\rEstimated time remaining: {time_remaining:.2f} seconds")
                    sys.stdout.flush()

            print()
            result /= counter                      # in place: no second full-length copy on the host
            estimated_sources = result.numpy()
            np.nan_to_num(estimated_sources, copy=False, nan=0.0)

            if mix.shape[1] > 2 * border and border > 0:
                estimated_sources = estimated_sources[..., border:-border]

    if config.training.target_instrument is None:
        return {k: v for k, v in zip(config.training.instruments, estimated_sources)}, first_chunk_time
    else:
        return {k: v for k, v in zip([config.training.target_instrument], estimated_sources)}, first_chunk_time
