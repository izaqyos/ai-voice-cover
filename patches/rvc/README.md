# RVC Patches for macOS Apple Silicon

These are modified files from the upstream RVC repository
(https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
that are required for the pipeline to work on macOS with Apple Silicon.

## Modified Files

### tools/infer_cli.py
- Added early `--device` argument parsing before torch imports
- Sets `PYTORCH_ENABLE_MPS_FALLBACK=1` and `OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES`
- Sets `weight_root` and `index_root` env vars (normally set by WebUI)
- Supports `RVC_FORCE_CPU=1` when `--device cpu` is passed
- Handles `--index_path none` as empty string (disables FAISS)

### configs/config.py
- `has_mps()` checks `RVC_FORCE_CPU` env var to allow forcing CPU even when MPS is available

### infer/lib/train/utils.py
- Replaced deprecated `fig.canvas.tostring_rgb()` with `fig.canvas.buffer_rgba()`
  in `plot_spectrogram_to_numpy()` and `plot_alignment_to_numpy()` (matplotlib 3.8+ API change)

### sitecustomize.py (installed into venv site-packages)
- Monkey-patches `torch.load` to default `weights_only=False`
- Required for PyTorch 2.6+ compatibility (though we pin torch<2.6 as primary fix)

## How to Apply

These files should be copied over the corresponding files in the cloned RVC repo.
The `voice_cover.py` script handles the setup automatically (step 2).
