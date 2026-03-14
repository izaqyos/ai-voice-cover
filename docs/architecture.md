# Architecture

## High-Level System Diagram

```
+------------------+       +------------------+       +------------------+
|                  |       |                  |       |                  |
|  Demucs v4.0.1   |       |  RVC v2          |       |  ffmpeg          |
|  (htdemucs)      |       |  (voice convert) |       |  (audio merge)   |
|                  |       |                  |       |                  |
|  Separate vocals |       |  Train model     |       |  Mix vocals +    |
|  from music      |       |  Convert vocals  |       |  instrumental    |
|                  |       |                  |       |                  |
+--------+---------+       +--------+---------+       +--------+---------+
         |                          |                          |
         |   Own Python venv        |   Own Python 3.10 venv   |   System binary
         |   (demucs-project/venv)  |   (RVC/.venv)            |   (brew)
         |                          |                          |
+--------+--------------------------+--------------------------+---------+
|                                                                        |
|                       voice_cover.py (orchestrator)                    |
|                                                                        |
+------------------------------------------------------------------------+
```

The orchestrator (`voice_cover.py`) is a single Python script that coordinates three independent tools, each isolated in its own environment. It does not import any ML libraries directly -- all heavy lifting is delegated via subprocess calls.

## Component Breakdown

### Demucs (Source Separation)

- **Version**: v4.0.1, `htdemucs` model
- **Mode**: Two-stems (`--two-stems=vocals`) -- produces `vocals.wav` and `no_vocals.wav`
- **Environment**: Dedicated virtualenv at `demucs-project/venv/`
- **Invocation**: Direct call to the `demucs` binary in the venv

Demucs uses a hybrid transformer architecture trained on the MUSDB18-HQ dataset. The two-stems mode skips separation into drums/bass/other and produces only vocals vs. everything else, which is faster and sufficient for this use case.

### RVC (Voice Conversion)

- **Version**: v2 architecture, cloned from the official RVC repository
- **Environment**: Separate Python 3.10 virtualenv at `Retrieval-based-Voice-Conversion-WebUI/.venv/`
- **Sub-components**:
  - **Preprocessing** -- resamples and slices audio into training segments
  - **F0 extraction** -- pitch detection using the `rmvpe` method
  - **HuBERT feature extraction** -- extracts speaker-independent features using a pretrained HuBERT model
  - **Training** -- trains a voice conversion model (generator + discriminator) for 200 epochs
  - **FAISS index** -- builds a nearest-neighbor index over training features (built but not used at inference due to Apple Silicon segfault)
  - **Inference** -- converts source vocals to target voice using the trained model

RVC is the most complex component. It depends on PyTorch, fairseq, and numerous other ML libraries. The orchestrator handles all dependency installation and patching automatically.

### ffmpeg (Audio Merging)

- **Invocation**: System `ffmpeg` binary
- **Operation**: `amix` filter combining two audio streams with independent volume controls
- **Output**: 192 kbps MP3

## Data Flow

```
                    Input Files
                    ===========
          may_voice_sample.wav     eliad_yom_huledet.mp3
                  |                         |
                  |                         |
                  |                    [Step 1: Demucs]
                  |                    htdemucs --two-stems=vocals
                  |                         |
                  |                  +------+------+
                  |                  |             |
                  |            vocals.wav    no_vocals.wav
                  |                  |             |
           [Step 2: Setup RVC]      |             |
           Clone repo, install      |             |
           deps, download models    |             |
                  |                  |             |
           [Step 3: Train]          |             |
           preprocess -> f0 ->      |             |
           hubert -> train ->       |             |
           faiss index              |             |
                  |                  |             |
             model.pth              |             |
                  |                  |             |
                  +-------+----------+             |
                          |                        |
                   [Step 4: Convert]               |
                   infer_cli.py                    |
                   CPU, pm f0, no FAISS            |
                          |                        |
                 converted_vocals.wav              |
                          |                        |
                          +--------+---------------+
                                   |
                            [Step 5: Merge]
                            ffmpeg amix
                                   |
                            final_output.mp3
```

## Directory Structure

### Project Root (`may_19/`)

The top-level directory contains the orchestrator, input files, and output files. Intermediate artifacts (separated tracks, converted vocals) also live here for easy inspection.

### `demucs-project/venv/`

A pre-existing Python virtualenv with Demucs installed. This is created manually before first use and not managed by the pipeline. It uses whatever Python version the system provides.

### `separated/htdemucs/<song_name>/`

Output directory for Demucs. Named after the model (`htdemucs`) and the input file stem. Contains `vocals.wav` and `no_vocals.wav`.

### `training_audio/`

Holds copies of voice samples used for RVC training. The pipeline copies the voice sample here so RVC's preprocessing can read from a dedicated directory.

### `Retrieval-based-Voice-Conversion-WebUI/`

The full RVC repository, cloned on first run. Key subdirectories:

- **`.venv/`** -- Python 3.10 virtualenv, created and managed by the pipeline. Contains a `.deps_installed` marker file to avoid reinstalling on resume.
- **`assets/hubert/`** -- Pretrained HuBERT base model (`hubert_base.pt`).
- **`assets/pretrained_v2/`** -- Pretrained RVC v2 generator and discriminator weights, used as starting points for training.
- **`assets/weights/`** -- Final trained model weights (`may_voice.pth`). This is the artifact used for inference.
- **`logs/<exp_name>/`** -- Training experiment directory containing:
  - `0_gt_wavs/` -- Preprocessed ground truth audio segments
  - `2a_f0/` -- Extracted F0 (pitch) contours
  - `2b-f0nsf/` -- F0 contours for neural source filter
  - `3_feature768/` -- HuBERT feature vectors (768-dim for v2)
  - `config.json` -- Training configuration (copied from `configs/v2/48k.json`)
  - `filelist.txt` -- Training manifest linking all feature files
  - `G_*.pth`, `D_*.pth` -- Generator and discriminator checkpoints
  - `added_IVF*_Flat_*.index` -- FAISS index file
- **`configs/v2/`** -- Model configuration JSON files for different sample rates.
- **`infer/modules/train/`** -- Training scripts (preprocess, extract, train).
- **`tools/`** -- Utility scripts including `infer_cli.py` for inference and `download_models.py` for fetching pretrained weights.
