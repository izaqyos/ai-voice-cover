# Technical Deep Dive

This document covers the non-obvious engineering decisions, platform-specific workarounds, and failure modes encountered while building a voice cover pipeline on macOS Apple Silicon.

## Dependency Management Strategy

RVC was designed for Linux with NVIDIA GPUs. Making it run on macOS with Apple Silicon required a multi-phase dependency installation strategy with several pinned versions and workarounds.

### Phase 1: Constrain the Package Manager

```python
run([RVC_PYTHON, "-m", "pip", "install", "pip<24.1"])
run([RVC_PYTHON, "-m", "pip", "install", "setuptools<71", "wheel"])
```

**Why pip < 24.1**: Starting with pip 24.1, the resolver became stricter about package metadata validation. The `omegaconf` package (a transitive dependency via fairseq) has broken metadata that newer pip rejects outright. Pinning to an older pip avoids this.

**Why setuptools < 71**: Several RVC dependencies use `pkg_resources` for runtime imports. Setuptools 71+ deprecated and began warning loudly about `pkg_resources`, and some packages fail to install without it being present in the expected form.

### Phase 2: Pin PyTorch

```python
run([RVC_PYTHON, "-m", "pip", "install", "torch<2.6", "torchvision<0.21", "torchaudio<2.6"])
```

PyTorch 2.6 changed the default value of `weights_only` in `torch.load()` from `False` to `True`. This breaks both RVC and fairseq, which pickle arbitrary Python objects in their model checkpoints. Pinning to < 2.6 is the first line of defense; a `sitecustomize.py` monkey-patch (described below) provides a second layer.

### Phase 3: Install Requirements (Excluding Problem Packages)

The pipeline reads RVC's `requirements.txt`, filters out `fairseq` and `aria2`, writes a cleaned `requirements_macos.txt`, and installs that.

**Why skip aria2**: The `aria2` Python package is a wrapper around the aria2c downloader binary. It is not available for macOS ARM64 via pip and is not needed -- the pipeline uses other download methods.

**Why skip fairseq**: Installing fairseq through normal pip resolution causes dependency conflicts with `hydra-core`. Fairseq pins `hydra-core >= 1.0.7, < 1.1`, but its metadata also pulls in `omegaconf` with version constraints that conflict with what other packages need.

### Phase 4: Install fairseq with --no-deps

```python
run([RVC_PYTHON, "-m", "pip", "install", "--no-deps", "fairseq==0.12.2"])
run([RVC_PYTHON, "-m", "pip", "install",
     "omegaconf", "hydra-core>=1.0.7,<1.1",
     "regex", "bitarray", "sacrebleu", "portalocker"])
```

By installing fairseq with `--no-deps`, we bypass the resolver entirely, then manually install only the runtime dependencies fairseq actually uses. This avoids the resolver fight between fairseq's declared dependencies and what is already installed.

### The sitecustomize.py Monkey-Patch

Even with PyTorch < 2.6, some code paths in RVC explicitly pass arguments to `torch.load()` that trigger the new behavior. The pipeline writes a `sitecustomize.py` into the RVC venv's `site-packages/` directory:

```python
"""Monkey-patch torch.load to default weights_only=False for RVC compat."""
import builtins
_original_import = builtins.__import__
_patched = False
def _patching_import(name, *args, **kwargs):
    global _patched
    module = _original_import(name, *args, **kwargs)
    if name == "torch" and not _patched:
        _patched = True
        _orig_load = module.load
        def _safe_load(*a, **kw):
            if "weights_only" not in kw:
                kw["weights_only"] = False
            return _orig_load(*a, **kw)
        module.load = _safe_load
    return module
builtins.__import__ = _patching_import
```

This intercepts every `import torch` and wraps `torch.load` so that any call without an explicit `weights_only` argument defaults to `False`. The `sitecustomize.py` file is automatically executed by Python before any user code, making it transparent to all RVC scripts.

## macOS Apple Silicon Compatibility

### MPS GPU Limitations

Apple's Metal Performance Shaders (MPS) backend for PyTorch supports many operations, but has a hard limit: tensors with more than 65,536 channels trigger a `NotImplementedError`. During RVC inference, the model's intermediate representations exceed this limit, making MPS inference impossible.

The solution: force CPU inference for the conversion step via `--device cpu`. Training still uses MPS where possible (HuBERT feature extraction uses `device="mps"`), but the final inference must run on CPU.

### FAISS Segfault

FAISS (Facebook AI Similarity Search) is used by RVC to find the nearest training feature vectors during inference, improving output quality. However, `faiss-cpu 1.7.3` (the latest version compatible with the RVC codebase) segfaults on Apple Silicon during the `faiss.search()` call.

The FAISS index is still built during training (Step 3f) because that code path works. But at inference time, the index is disabled:

```python
"--index_path", "none",
"--index_rate", "0.0",
```

The quality impact is minimal for single-speaker models trained on small datasets. FAISS retrieval matters more for multi-speaker scenarios or when the training data is large and diverse.

### numpy Version Constraints

RVC's codebase was written against numpy 1.x APIs. Python 3.10 is the latest Python version that supports numpy 1.23.5, which is the version RVC expects. This is one of the reasons the pipeline specifically requires Python 3.10 rather than a newer version.

### matplotlib API Change and Bytecode Caching

RVC's training visualization code calls `canvas.tostring_rgb()`, which was removed in newer matplotlib versions in favor of `canvas.buffer_rgba()`. The fix required patching the RVC source. An additional complication: Python's `.pyc` bytecode cache files continued to execute the old code even after the `.py` files were patched. The environment variable `PYTHONDONTWRITEBYTECODE=1` is set in `run_rvc()` to prevent stale bytecode from being used:

```python
env["PYTHONDONTWRITEBYTECODE"] = "1"
```

## Pipeline Steps in Detail

### Step 1: Source Separation (Demucs)

**Input**: `eliad_yom_huledet.mp3` (target song)
**Output**: `separated/htdemucs/eliad_yom_huledet/vocals.wav`, `no_vocals.wav`

Calls the `demucs` binary from its dedicated venv with `--two-stems=vocals`. The htdemucs model is a hybrid transformer that operates on both the waveform and spectrogram simultaneously. Two-stems mode merges the drums/bass/other stems into a single instrumental track.

**Skip logic**: If both `vocals.wav` and `no_vocals.wav` already exist, the step is skipped entirely.

### Step 2: RVC Environment Setup

**Input**: Internet connection (first run)
**Output**: Fully configured RVC virtualenv with all dependencies and pretrained models

This step is idempotent. It performs these sub-steps:
1. Clone the RVC repository if not already present.
2. Create a Python 3.10 virtualenv if not already present.
3. Install all dependencies (the multi-phase strategy described above) if the `.deps_installed` marker is absent.
4. Write the `sitecustomize.py` monkey-patch.
5. Download pretrained models (HuBERT base, RVC v2 generator/discriminator) if not already present.

The `.deps_installed` marker file at `.venv/.deps_installed` ensures that the expensive dependency installation only runs once. If installation fails partway through, the marker is not written and the next run retries from scratch.

### Step 3: Voice Model Training

**Input**: `may_voice_sample.wav` (voice sample)
**Output**: `Retrieval-based-Voice-Conversion-WebUI/assets/weights/may_voice.pth`

Training has six sub-steps:

**3a. Preprocess**: Resamples audio to the target sample rate (48 kHz), splits into overlapping 3-second segments, and writes them to `logs/may_voice/0_gt_wavs/`.

**3b. F0 Extraction**: Extracts fundamental frequency (pitch) contours from each segment using the `rmvpe` (Robust Vocal Pitch Estimation) method. Outputs are numpy arrays saved to `logs/may_voice/2a_f0/` and `logs/may_voice/2b-f0nsf/`.

**3c. HuBERT Feature Extraction**: Runs each audio segment through the pretrained HuBERT model to extract 768-dimensional feature vectors (v2 architecture). These features capture phonetic content independent of speaker identity. Runs on MPS (`device="mps"`) with `is_half=False` (MPS does not support half precision).

**3d. Filelist Generation**: Creates `filelist.txt` linking each ground truth wav to its corresponding feature, F0, and F0-NSF files. Format: `gt_path|feature_path|f0_path|f0nsf_path|speaker_id`. Speaker ID is always 0 for single-speaker training.

**3e. Model Training**: Trains the RVC v2 model for 200 epochs with batch size 4. Uses pretrained generator (`f0G48k.pth`) and discriminator (`f0D48k.pth`) as initialization. Checkpoints are saved every 25 epochs. The `f0` flag is set to 1, enabling pitch-aware conversion.

**3f. FAISS Index**: Builds an IVF-Flat index over all HuBERT feature vectors. The number of IVF cells is computed as `min(16 * sqrt(N), N / 39)`. The index is written to the experiment directory but is not used during inference (see Apple Silicon compatibility section).

**Skip logic**: If the final weights file exists at `assets/weights/may_voice.pth`, the entire step is skipped.

### Step 4: Vocal Conversion

**Input**: `separated/htdemucs/eliad_yom_huledet/vocals.wav`, trained model
**Output**: `converted_vocals.wav`

Calls RVC's `infer_cli.py` with these key parameters:
- `--device cpu` -- forced due to MPS channel limit
- `--f0method pm` -- parselmouth pitch detection (fast, CPU-friendly)
- `--index_path none`, `--index_rate 0.0` -- FAISS disabled
- `--f0up_key 0` -- no pitch shift (configurable via `PITCH_SHIFT`)
- `--rms_mix_rate 0.25` -- blend 25% of original RMS energy to preserve dynamics
- `--protect 0.33` -- protect voiceless consonants from artifacts

**Skip logic**: If `converted_vocals.wav` exists and is non-empty, the step is skipped.

### Step 5: Audio Merging

**Input**: `converted_vocals.wav`, `separated/htdemucs/eliad_yom_huledet/no_vocals.wav`
**Output**: `final_output.mp3`

Uses ffmpeg's `amix` filter to combine the two audio streams:

```
ffmpeg -y \
  -i converted_vocals.wav \
  -i no_vocals.wav \
  -filter_complex "[0:a]volume=1.2[v];[1:a]volume=1.0[i];[v][i]amix=inputs=2:duration=longest" \
  -b:a 192k \
  final_output.mp3
```

The `duration=longest` flag ensures the output matches the longer input track. Volume multipliers are configurable (`VOCAL_VOLUME`, `INSTRUMENTAL_VOLUME`).

**Skip logic**: If `final_output.mp3` exists and is non-empty, the step is skipped.

## Error Handling and Resume Logic

The pipeline uses two complementary strategies for resilience:

### Output-Based Skip Logic

Every step checks for the existence of its output files before running. If outputs already exist, the step prints a message and returns immediately. This makes the pipeline naturally idempotent -- running it twice produces the same result without repeating work.

### The --from-step Flag

```bash
python voice_cover.py --from-step 4
```

This allows jumping directly to a specific step, bypassing earlier steps entirely. This is useful when:
- A step fails and you fix something manually, then want to continue
- You want to re-run a later step after changing configuration (e.g., pitch shift)
- You want to skip slow steps during development

Note that `--from-step` does not delete existing outputs. To force a step to re-run, delete its output file manually.

### Failure Behavior

The `run()` helper checks the return code of every subprocess call and exits immediately on failure (`sys.exit(1)`). There is no retry logic -- the assumption is that failures need human investigation. The output-based skip logic means that after fixing the issue, you can simply re-run the pipeline and it will resume from where it left off.

The `file_exists()` helper provides clear error messages when expected input files are missing, preventing confusing downstream failures.

## Performance Characteristics

| Step | Duration (approx.) | Bottleneck | Disk Usage |
|------|-------------------|------------|------------|
| 1. Demucs separation | 1-3 min | CPU/GPU compute | ~80 MB (two WAV files) |
| 2. RVC setup | 5-15 min (first run) | Network download | ~1.5 GB (venv + models) |
| 3. Training (200 epochs) | 30-90 min | CPU/MPS compute | ~1.8 GB (logs + checkpoints) |
| 4. Vocal conversion | 5-15 min | CPU compute | ~19 MB (one WAV file) |
| 5. ffmpeg merge | < 5 sec | Trivial | ~4.5 MB (MP3) |

Total first-run time is roughly 45 minutes to 2 hours depending on the length of the target song and the voice sample. Subsequent runs with existing outputs skip completed steps instantly.

Step 2 (RVC setup) drops to near-zero on subsequent runs due to the `.deps_installed` marker. Step 4 is the main candidate for optimization -- moving to MPS inference would provide a significant speedup, but requires either a newer FAISS build or an RVC architecture change to stay within MPS channel limits.

Total disk footprint for a complete run is approximately 3.5 GB, dominated by the RVC virtualenv, pretrained models, and training logs.
