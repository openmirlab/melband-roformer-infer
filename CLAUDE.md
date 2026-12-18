# melband-roformer-infer -- CLAUDE.md

## Scope

melband-roformer-infer is an inference-only package wrapping Mel-Band
RoFormer music source separation. It reprovides the
[lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer)
`MelBandRoformer` architecture as a pip-installable, PyTorch-based CLI +
Python API with automatic checkpoint management: no training code, no UVR
GUI dependency. Given an input folder of WAV files, it produces
`*_vocals.wav` / `*_instrumental.wav` stems per track (or category-specific
stems for non-vocal models). See README.md for the public API, CLI, and
full model registry.

**In scope**: inference (forward pass) only; a 115-entry registry
(`src/mel_band_roformer/data/melband_models.json`, bulk-imported from
python-audio-separator's `models.json` "roformer" list) spanning vocals,
instrumental, karaoke, denoise, dereverb, crowd, general, and aspiration
checkpoints; sha256-verified auto-download with a configurable-dir UX
contract (explicit arg > `$MELBAND_ROFORMER_MODELS_PATH` >
`~/.cache/melband-roformer-infer`, legacy `./models` honored as a read
fallback); manual/offline install path; a download CLI
(`melband-roformer-download`) independent of the inference CLI.

**Out of scope, forever**: training/fine-tuning code, the UVR GUI itself,
hosting or mirroring checkpoint bytes in this repo's git history (weights
are always fetched at runtime -- see README's "What This Project Will NEVER
Bundle").

## Module layout

- `src/mel_band_roformer/mel_band_roformer.py` -- the `MelBandRoformer`
  model architecture (from lucidrains/BS-RoFormer), largely unmodified.
  Splits the STFT into perceptually-spaced mel bands (via librosa's mel
  filter bank) rather than BS-Roformer's linear band split; overlapping
  bands are averaged back onto shared frequency bins post-inference.
- `src/mel_band_roformer/attend.py` -- attention core with automatic
  flash/math/mem-efficient SDPA backend selection.
- `src/mel_band_roformer/model_registry.py` -- `MelBandModel` +
  `MODEL_REGISTRY`, backed by `data/melband_models.json` so new models
  don't need a code change. `MODEL_REGISTRY.get()` accepts slug, friendly
  name, or checkpoint filename.
- `src/mel_band_roformer/download.py` -- checkpoint/config download, sha256
  verification, models-dir resolution, and the `melband-roformer-download`
  CLI. `ensure_model_assets()` is the auto-download entry point
  `inference.py` calls on first use. Resolution precedence per asset:
  `data/overrides.json` entry > packaged local file under `configs/`
  (configs only) > `DEFAULT_CKPT_BASE_URL`/`DEFAULT_CONFIG_BASE_URL`
  construction (the fallback most of the registry's ~68 bulk-imported
  entries still rely on, and many of those default-constructed URLs were
  never actually live -- see CHANGELOG.md).
- `src/mel_band_roformer/inference.py` -- the `melband-roformer-infer` CLI:
  folder-batch separation, chunked overlap-add (via `utils.demix_track`),
  weights auto-resolve via `download.py`. `run_folder()` owns folder
  iteration, stem naming, residual derivation, the manifest, and the Torch
  inference itself in one place; it is also the entry point
  `MelBandRoformerSession.infer()` (`clean_api.py`) calls directly with its
  own resident model. Loads configs through `SafeLoaderWithTuple` so
  community configs' `!!python/tuple` YAML tags never reach a real object
  constructor. `_resolve_device`/`_select_device` are the single owner of
  device resolution: CPU and CUDA only -- any other device string, including
  `mps`, raises `ValueError` rather than being silently downgraded or
  misinterpreted. This package has no MLX backend or Apple Silicon (MPS)
  support (an experimental MLX backend + `backend=` argument existed
  2026-07-31 through this removal, decided 2026-09-14; never released).
- `src/mel_band_roformer/checkpoints.py` -- package-owned checkpoint metadata
  and validation for the strict TOML registry (`config/checkpoints.toml`, 37
  models/74 artifacts, schema.version=1), layered on top of the legacy 115-entry
  `data/melband_models.json` that `model_registry.py` still primarily backs.
  `load_checkpoints` raises `ValueError` for a malformed schema/artifact;
  `checkpoint_metadata` raises `KeyError` for a model absent from this TOML
  registry -- a distinct failure mode from a malformed file. `download.py`
  and `clean_api.py` look here first for stricter metadata and fall back to
  JSON-only handling otherwise.
- `src/mel_band_roformer/clean_api.py` -- `MelBandRoformerSession` /
  `MelBandRoformerSeparator`, the additive lifecycle facade: load once, infer
  many times, then release GPU memory explicitly. Session inference calls
  `inference.run_folder()` directly with its own resident model and returns
  the exact files it wrote instead of reconstructing output paths from
  convention.
- `src/mel_band_roformer/utils.py` -- `demix_track` (chunked windowed
  overlap-add inference; its chunk_size lookup falls back from the
  `inference` config section to the `audio` section, since some config
  schema variants only declare it there),
  `get_model_from_config` (filters a raw config down to `MelBandRoformer`'s
  actual constructor params and restores the tuple-typed ones yaml flattens
  to lists), `load_checkpoint_state` (thin `torch.load` wrapper both
  `inference.py` and `clean_api.py` share).
- `src/mel_band_roformer/data/melband_models.json` -- the model registry
  data (115 entries).
- `src/mel_band_roformer/data/overrides.json` -- the live patch point for
  dead URLs: when a host 404s, edit this file first, before touching
  `download.py`.
- `src/mel_band_roformer/data/checksums.json` -- recorded sha256 + size for
  94 known-live assets; assets without a recorded hash fall back to a
  non-empty-size check and print a warning saying so.
- `tools/check_weights_liveness.py` -- HEADs every registry URL; needs
  network, not run in default CI (see Testing below).

## Weights hosting (org constitution article 4)

The 173 registry entries reference third-party checkpoint hosts at runtime;
no weights are committed here, and the default Kim config is packaged. This
registry was bulk-imported from
python-audio-separator's `models.json`, which shares checkpoint/config
filenames but not necessarily a live download URL for each entry -- a
2026-07-12 audit found most of the ~68 bulk-imported (non-overridden)
entries had never been wired to a real URL. After the 2026-07-23 scout:
**57 of the then-99 models were verified fully usable** (checkpoint and config
both live at that time, with recorded sha256). This historical count does not
certify all 115 current entries. The older 2026-07-12 audit also records dead or
partially dead legacy entries; those remain in the registry for compatibility
but are not declared in package-owned known-good checkpoint metadata. Two
HF-hosted overrides (`inst_gaboxFv8.ckpt`, `inst_gaboxFv8B.ckpt`) were newly
confirmed dead in the earlier 2026-07-12 pass.

The recommended default (`melband-roformer-kim-vocals`, Kimberley Jensen's
original model) remains usable: the checkpoint URL is live, and its config
normally comes from the package's SHA-verified local copy. The previous
third-party config URL returned 404 on 2026-11-14; the strict manifest now
points to an immutable copy in this repo at `8fd9c568`, with identical SHA-256.
Provenance for the karaoke-by-gabox override moved once
already, discovered by outage rather than announcement: the original
`jarredou` Hugging Face account was deleted (confirmed gone during the
2026-07 audit) and the override was repointed to a Politrees/UVR_resources
mirror.

The 2026-07-23 scout added fourteen strict-load and short-forward-probed MelBand
models to `config/checkpoints.toml`: pcunwa Big Beta 7 and Inst V2, becruily
vocals/instrumental/deux/karaoke/guitar, anvuew de-reverb main/less-aggressive/
mono, and Sucial aspiration main/less-aggressive plus de-reverb-echo v1/v2.
The follow-up MelBand scout added six more strict-load and short-forward-probed
entries from nomadkaraoke/python-audio-separator's model-configs release:
Mel-RoFormer Viperx 1143, InstVoc Duality V1/V2, De-Reverb Big/Super Big, and
De-Reverb-Echo Fused. The probed De-Reverb-Echo V2 release asset was skipped
because its checkpoint hash already matches the existing Sucial V2 entry.
The inference output contract now
uses the config-declared stems for multi-output models and derives a residual
only for single-target models.

The 2026-07-31 pcunwa inventory adds direct metadata for all 20 Mel-Band
checkpoints: Big Beta 1-7, Small V1, Instrumental V1/V1e/V1e Plus/V1 Plus Test,
Kim FT/FT2/FT2 Bleedless/FT3 Previous, and InstVoc Duality V1/V2. All share the
existing `MelBandRoformer` implementation; the variation is configuration-only.

`data/overrides.json` is the single patch point for a future re-host; it
does not require a code change. See README's "What This Project Will NEVER
Bundle" for the user-facing contract (auto-download, manual path, sha256
verification, cache location).

## Testing

Run with `uv run pytest -q` (installs via `uv sync --extra dev`; see
Development below). Test files:

- `tests/test_model_configs.py` -- every bundled/downloaded config loads via
  `yaml.safe_load()`, the `!!python/tuple`-to-tuple conversion runs, and
  models instantiate without beartype errors.
- `tests/test_download.py` -- packaged-config matching and override-URL
  resolution regressions.
- `tests/test_weights_ux.py` -- sha256 verification wiring (a wrong hash
  must delete the file, not ship it) and models-dir resolution precedence,
  offline (temp files + monkeypatched `requests`).
- `tests/test_weights_liveness.py` -- HEADs every registry URL for real.
  Marked `network` and **deselected by default**
  (`addopts = "-m 'not network'"` in pyproject.toml); CI never needs network
  access. Run explicitly before a release: `pytest -m network
  tests/test_weights_liveness.py -v`, or `python
  tools/check_weights_liveness.py` directly.
- `tests/test_pcunwa_coverage.py` -- locks the 20-checkpoint pcunwa Mel-Band
  inventory and its direct revision-pinned artifact metadata.
- `tools/probe_pcunwa_models.py` -- downloads, strict-loads, and optionally runs
  a short forward pass for the pcunwa inventory.
- `tests/test_twin_backports.py` -- regressions ported from bs-roformer-infer
  (this project's fork sibling) that had drifted out of sync; see
  CHANGELOG.md's `[0.1.3]` entry.
- `tests/test_session_contract.py` -- offline lifecycle and checkpoint-resolver
  contracts for `MelBandRoformerSession`: reuse-then-reload-and-close, a failed
  load staying visible through the context manager, `cache_info()`'s
  read-only-vs-custom-URL reporting, and TOML metadata driving the default
  download path.
- `tests/test_output_manifest.py` -- pins the contract that `run_folder()` and
  the session API return the exact files they wrote, rather than forcing
  callers to infer outputs from model defaults or filename conventions.
  Offline, via monkeypatched `demix_track()` and tiny temp WAVs.
- `tests/test_device_resolution.py` -- pins device resolution at both call
  sites (`_select_device`/CLI, `MelBandRoformerSession.load()`): legacy
  auto-selection, explicit `cpu`/`cuda`/`cuda:N` pass-through and
  unavailable-accelerator refusal, and that `device="mps"` raises
  `ValueError` -- this package has no Apple Silicon (MPS) or MLX support.

CI (`.github/workflows/test.yml`) matrixes Python 3.10-3.13, all
`not network`-marked. Locally verified: `uv run pytest -q` -- 78 passed, 229
deselected, 0 failed.

## File-top header convention

Every load-bearing module under `src/mel_band_roformer/` starts with a
header of this shape (as the module docstring): one-line title, then 2-3
sentences on what the file is for and why it's shaped this way (including
known failure modes and the fix, where relevant), then a `Reads:` line
naming what it imports from inside the package. This convention is already
in place across the package (see `download.py`, `inference.py`,
`model_registry.py`, `utils.py`, `attend.py`); keep headers in sync as files
change.

## Development

```bash
uv sync --extra dev      # install package + dev deps (pytest, ruff)
uv run pytest -q         # unit tests (network-marked tests deselected)
uv run ruff check .      # lint
```

`pip install -e ".[dev]"` is the pip-only equivalent (used by
`.github/workflows/publish.yml`'s release-gate test run).

## Distribution policy (2026-10-05)

Install the current source from `https://github.com/openmirlab/melband-roformer-infer`. GitHub release workflows verify and build distributions but do not upload to PyPI. Existing PyPI versions, where any exist, are historical snapshots. Update installation examples to use Git when changing this package.

## Memory changes (2026-12-18, issue 5)

- `demix_track` keeps whole-track tensors on the CPU. The weighted product is still
  computed on the device, and fp32 addition and division are IEEE-exact on either
  device, so outputs are unchanged. Verified with the Kim golden tests (bit-exact) and
  a whole-song SHA-256 comparison against the previous main on 5- and 30-minute inputs.
- `prepare_model_for_inference` freezes parameters and, on CUDA, stores `nn.Linear`
  weights in fp16; `tests/test_prepare_model.py` checks equality under autocast.
- `tests/test_memory_length.py` fails on the previous main (400 s peaks 0.38 GB above
  40 s) and passes with this change; it self-skips without CUDA or the cached checkpoint.

## Row groups (2026-12-18, issue 5)

- `_row_grouped` runs Transformer rows in groups when the input shape `(rows, sequence,
  dim)` is in `VERIFIED_ROW_GROUPS`. Exact counts are shape-specific: chunk 352800 /
  dim 384 (Kim, voc-fv4) and chunk 529200 / dim 512 (big-beta-6) have them; chunk
  485100 / dim 384 (big-beta5e, inst, karaoke, bleed-suppressor) had none from 1 to 16.
- Verified: Kim golden bit-exact; Kim, big-beta-6 and big-beta5e identical to main on a
  5-minute song; idle interleaved A/B: Kim 8.0 -> 6.5 s, big-beta-6 9.4 -> 6.4 s; the
  unlisted big-beta5e showed no measurable change in an order-balanced 6-round run.
  `test_memory_length` fails without row groups (Kim 1.17 GB > 1.0 GB).

