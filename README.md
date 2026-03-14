# Voice Cover Pipeline

A fully automated pipeline that takes a voice sample and a target song, then produces an AI-generated cover of that song in the cloned voice. Built around [Demucs](https://github.com/facebookresearch/demucs) for source separation and [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) for voice conversion, adapted to run on macOS Apple Silicon.

## How It Works

```
voice_sample.wav ----+
                     |
                     v
              +-------------+     +-------------+     +--------------+
target.mp3 ->| 1. Demucs   |---->| 2. Setup    |---->| 3. Train     |
              | (separate)  |     |    RVC      |     |    Voice     |
              +------+------+     +-------------+     |    Model     |
                     |                                 +------+-------+
                     |                                        |
                vocals.wav   no_vocals.wav                model.pth
                     |            |                           |
                     v            |                           v
              +--------------+    |                  +--------------+
              | 4. Convert   |<---+                  |              |
              |    Vocals    |<----- model.pth ------|              |
              +------+-------+                       +--------------+
                     |
           converted_vocals.wav
                     |            no_vocals.wav
                     v                 |
              +--------------+         |
              | 5. Merge     |<--------+
              |   (ffmpeg)   |
              +--------------+
                     |
                     v
              final_output.mp3
```

## Prerequisites

- **macOS** with Apple Silicon (tested on M4 Pro)
- **Python 3.10** -- `brew install python@3.10`
- **ffmpeg** -- `brew install ffmpeg`
- **Demucs** virtualenv already set up at `./demucs-project/venv/`
- **Internet connection** on first run (clones RVC repo, downloads pretrained models)
- **~4 GB free disk space** (pretrained models ~500 MB, training artifacts ~1.3 GB, model weights ~494 MB)

## Quick Start

1. Place your voice sample as `may_voice_sample.wav` in the project root.
2. Place the target song as `eliad_yom_huledet.mp3` in the project root.
3. Run:

```bash
python voice_cover.py
```

The pipeline runs all five steps sequentially. The final output is written to `final_output.mp3`.

### Resuming from a Specific Step

If a run is interrupted or you want to re-run a later stage:

```bash
python voice_cover.py --from-step 4   # resume from vocal conversion
```

Valid step numbers: 1 (separate), 2 (setup RVC), 3 (train), 4 (convert), 5 (merge).

## Configuration

All configuration lives as constants at the top of `voice_cover.py`:

| Parameter              | Default    | Description                                           |
|------------------------|------------|-------------------------------------------------------|
| `PITCH_SHIFT`          | `0`        | Semitones to shift pitch. +12 = up one octave.        |
| `VOCAL_VOLUME`         | `1.2`      | Volume multiplier for converted vocals in final mix.  |
| `INSTRUMENTAL_VOLUME`  | `1.0`      | Volume multiplier for instrumental in final mix.      |
| `SAMPLE_RATE`          | `48k`      | Training sample rate (`32k`, `40k`, or `48k`).        |
| `TOTAL_EPOCHS`         | `200`      | Number of training epochs.                            |
| `BATCH_SIZE`           | `4`        | Training batch size.                                  |
| `SAVE_EVERY`           | `25`       | Save a checkpoint every N epochs.                     |
| `EXP_NAME`             | `may_voice`| Experiment name (used for model file naming).         |

## Project Structure

```
may_19/
├── voice_cover.py              # Main pipeline orchestrator
├── may_voice_sample.wav        # Input: voice sample for cloning
├── eliad_yom_huledet.mp3       # Input: target song
├── final_output.mp3            # Output: the finished voice cover
├── converted_vocals.wav        # Intermediate: vocals after voice conversion
├── demucs-project/
│   └── venv/                   # Demucs Python virtualenv
├── separated/
│   └── htdemucs/
│       └── eliad_yom_huledet/
│           ├── vocals.wav      # Extracted vocals from target song
│           └── no_vocals.wav   # Extracted instrumental from target song
├── training_audio/             # Voice sample(s) copied here for RVC training
├── Retrieval-based-Voice-Conversion-WebUI/
│   ├── .venv/                  # RVC Python 3.10 virtualenv
│   ├── assets/
│   │   ├── hubert/             # HuBERT pretrained model
│   │   ├── pretrained_v2/      # RVC v2 pretrained generator/discriminator
│   │   └── weights/            # Trained model weights (*.pth)
│   ├── logs/
│   │   └── may_voice/          # Training experiment directory
│   └── ...                     # RVC source code
└── docs/
    ├── architecture.md
    └── technical-deep-dive.md
```

## Presentation

A visual showcase of the project is available as a GitHub Pages site:

**[https://izaqyos.github.io/ai-voice-cover/](https://izaqyos.github.io/ai-voice-cover/)**

Navigate with arrow keys or click through 9 slides covering the pipeline, tech stack, and Apple Silicon challenges. Source is in `presentation/`.

## Known Limitations

- **macOS only** -- tested exclusively on macOS with Apple Silicon (M4 Pro). Linux/Windows would need different dependency handling.
- **CPU inference** -- MPS (Metal) GPU backend hits a `channels > 65536` limitation during inference, forcing a fallback to CPU.
- **No FAISS index at inference** -- `faiss-cpu 1.7.3` segfaults on Apple Silicon during `faiss.search`. The index is built during training but not used during conversion. Quality impact is minimal.
- **Single voice sample** -- the pipeline is set up for one voice sample file, though RVC supports multiple.
- **Hardcoded file paths** -- input/output file names are constants rather than CLI arguments.

## License

This project is a personal tool. RVC and Demucs have their own respective licenses.
