#!/usr/bin/env python3
"""
Voice Cover Pipeline
====================
Takes a voice sample + target song → outputs the song sung in the cloned voice.

Steps:
  1. Separate vocals/instrumental from target song (demucs)
  2. Clone & setup RVC (if not already present)
  3. Train voice model on your sample
  4. Convert extracted vocals using trained model
  5. Merge converted vocals + instrumental → final MP3

Usage:
  python voice_cover.py

Requirements:
  - ffmpeg installed (brew install ffmpeg)
  - demucs venv at ./demucs-project/venv/
  - Internet connection (first run only, for RVC clone + model downloads)
"""

import argparse
import os
import sys
import glob
import shutil
import subprocess
import tempfile

# ─── Configuration ───────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Input files
VOICE_SAMPLE = os.path.join(BASE_DIR, "may_voice_sample.wav")
TARGET_SONG = os.path.join(BASE_DIR, "eliad_yom_huledet.mp3")

# Output
FINAL_OUTPUT = os.path.join(BASE_DIR, "final_output.mp3")

# Demucs
DEMUCS_VENV = os.path.join(BASE_DIR, "demucs-project", "venv")
DEMUCS_BIN = os.path.join(DEMUCS_VENV, "bin", "demucs")
SEPARATED_DIR = os.path.join(BASE_DIR, "separated", "htdemucs", "eliad_yom_huledet")

# RVC
RVC_DIR = os.path.join(BASE_DIR, "Retrieval-based-Voice-Conversion-WebUI")
RVC_VENV = os.path.join(RVC_DIR, ".venv")
RVC_PYTHON = os.path.join(RVC_VENV, "bin", "python")
RVC_REPO = "https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI.git"
RVC_BASE_PYTHON = "/opt/homebrew/bin/python3.10"  # RVC built for Python 3.10

# Training params
EXP_NAME = "may_voice"
SAMPLE_RATE = "48k"
SAMPLE_RATE_INT = "48000"
VERSION = "v2"
BATCH_SIZE = "4"
TOTAL_EPOCHS = "200"
SAVE_EVERY = "25"
PITCH_SHIFT = 0  # semitones: +12 up octave, -12 down octave, 0 no change

# Vocal mix (adjust these to taste)
VOCAL_VOLUME = 1.2
INSTRUMENTAL_VOLUME = 1.0


# ─── Helpers ─────────────────────────────────────────────────────────────────

def step(msg):
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}\n")


def run(cmd, cwd=None, env=None):
    """Run a command, stream output, raise on failure."""
    print(f"  $ {' '.join(cmd) if isinstance(cmd, list) else cmd}")
    result = subprocess.run(cmd, cwd=cwd, env=env)
    if result.returncode != 0:
        print(f"\n  ERROR: Command failed with exit code {result.returncode}")
        sys.exit(1)


def run_rvc(cmd_args, cwd=None):
    """Run a command using the RVC venv python."""
    env = os.environ.copy()
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PATH"] = os.path.join(RVC_VENV, "bin") + ":" + env.get("PATH", "")
    run([RVC_PYTHON] + cmd_args, cwd=cwd or RVC_DIR, env=env)


def output_ready(path):
    """Check if an output file exists and is non-empty."""
    return os.path.isfile(path) and os.path.getsize(path) > 0


def file_exists(path, label):
    """Check if a file exists, exit with message if not."""
    if not os.path.isfile(path):
        print(f"  ERROR: {label} not found at: {path}")
        sys.exit(1)


# ─── Step 1: Separate vocals from instrumental ──────────────────────────────

def step1_separate():
    step("Step 1: Separating vocals from instrumental (demucs)")

    vocals_path = os.path.join(SEPARATED_DIR, "vocals.wav")
    instrumental_path = os.path.join(SEPARATED_DIR, "no_vocals.wav")

    if os.path.isfile(vocals_path) and os.path.isfile(instrumental_path):
        print("  Already separated, skipping.")
        return vocals_path, instrumental_path

    file_exists(TARGET_SONG, "Target song")
    file_exists(DEMUCS_BIN, "Demucs binary")

    run([
        DEMUCS_BIN, "--two-stems=vocals",
        "-o", os.path.join(BASE_DIR, "separated"),
        TARGET_SONG,
    ])

    file_exists(vocals_path, "Separated vocals")
    file_exists(instrumental_path, "Separated instrumental")
    print(f"  Vocals:       {vocals_path}")
    print(f"  Instrumental: {instrumental_path}")
    return vocals_path, instrumental_path


# ─── Step 2: Clone & setup RVC ──────────────────────────────────────────────

def step2_setup_rvc():
    step("Step 2: Setting up RVC")

    # Clone if needed
    if not os.path.isdir(RVC_DIR):
        print("  Cloning RVC repository...")
        run(["git", "clone", RVC_REPO], cwd=BASE_DIR)
    else:
        print("  RVC repo already cloned.")

    # Create venv if needed
    rvc_deps_marker = os.path.join(RVC_VENV, ".deps_installed")
    if not os.path.isfile(RVC_PYTHON):
        print(f"  Creating RVC virtual environment (using {RVC_BASE_PYTHON})...")
        if not os.path.isfile(RVC_BASE_PYTHON):
            print(f"  ERROR: Python 3.10 not found at {RVC_BASE_PYTHON}")
            print("  Install it with: brew install python@3.10")
            sys.exit(1)
        run([RVC_BASE_PYTHON, "-m", "venv", RVC_VENV])

    if not os.path.isfile(rvc_deps_marker):
        # Use pip<24.1 — newer pip rejects omegaconf's broken metadata
        print("  Pinning pip<24.1 (needed for omegaconf compatibility)...")
        run([RVC_PYTHON, "-m", "pip", "install", "pip<24.1"])
        run([RVC_PYTHON, "-m", "pip", "install", "setuptools<71", "wheel"])

        # Pin torch<2.6 — v2.6+ changed weights_only default which breaks RVC+fairseq
        print("  Installing PyTorch <2.6 (MPS-capable)...")
        run([RVC_PYTHON, "-m", "pip", "install",
             "torch<2.6", "torchvision<0.21", "torchaudio<2.6"])

        # ── Install strategy ──
        # 1. Install everything EXCEPT fairseq and aria2 first
        # 2. Install fairseq with --no-deps (its resolver fights hydra-core)
        # 3. Install fairseq's actual runtime deps manually
        print("  Installing RVC requirements (phase 1: all except fairseq)...")
        skip_packages = {"aria2", "fairseq"}
        req_path = os.path.join(RVC_DIR, "requirements.txt")
        filtered_reqs = []
        with open(req_path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                pkg_name = line.split(">=")[0].split("==")[0].split(";")[0].strip().lower()
                if pkg_name in skip_packages:
                    print(f"    Deferred: {line}")
                    continue
                filtered_reqs.append(line)

        filtered_req_path = os.path.join(RVC_DIR, "requirements_macos.txt")
        with open(filtered_req_path, "w") as f:
            f.write("\n".join(filtered_reqs))
        run([RVC_PYTHON, "-m", "pip", "install", "-r", filtered_req_path],
            cwd=RVC_DIR)

        print("  Installing fairseq (phase 2: --no-deps to bypass resolver)...")
        run([RVC_PYTHON, "-m", "pip", "install", "--no-deps", "fairseq==0.12.2"])
        # Install fairseq's runtime deps that aren't already present
        run([RVC_PYTHON, "-m", "pip", "install",
             "omegaconf", "hydra-core>=1.0.7,<1.1",
             "regex", "bitarray", "sacrebleu", "portalocker"])

        # Monkey-patch torch.load via sitecustomize.py in the venv
        # PyTorch 2.6+ defaults weights_only=True which breaks RVC + fairseq
        print("  Installing torch.load compatibility patch...")
        site_pkg = os.path.join(RVC_VENV, "lib", "python3.10", "site-packages")
        sitecustomize = os.path.join(site_pkg, "sitecustomize.py")
        with open(sitecustomize, "w") as f:
            f.write('''\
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
''')

        # Mark deps as installed so we don't redo on resume
        with open(rvc_deps_marker, "w") as f:
            f.write("done")
        print("  All dependencies installed and patched successfully.")
    else:
        print("  RVC venv already set up.")

    # Download pretrained models if needed
    hubert_path = os.path.join(RVC_DIR, "assets", "hubert", "hubert_base.pt")
    if not os.path.isfile(hubert_path):
        print("  Downloading pretrained models...")
        run_rvc(["tools/download_models.py"])
    else:
        print("  Pretrained models already downloaded.")


# ─── Step 3: Train voice model ──────────────────────────────────────────────

def step3_train():
    step("Step 3: Training voice model")

    exp_dir = os.path.join(RVC_DIR, "logs", EXP_NAME)
    weights_path = os.path.join(RVC_DIR, "assets", "weights", f"{EXP_NAME}.pth")

    if os.path.isfile(weights_path):
        print(f"  Model already trained: {weights_path}")
        return weights_path

    # Prepare training audio directory
    training_audio_dir = os.path.join(BASE_DIR, "training_audio")
    os.makedirs(training_audio_dir, exist_ok=True)

    # Copy voice sample to training dir
    dest = os.path.join(training_audio_dir, "may_voice_sample.wav")
    if not os.path.isfile(dest):
        file_exists(VOICE_SAMPLE, "Voice sample")
        shutil.copy2(VOICE_SAMPLE, dest)

    # Setup experiment directory + config
    os.makedirs(exp_dir, exist_ok=True)
    config_src = os.path.join(RVC_DIR, "configs", VERSION, f"{SAMPLE_RATE}.json")
    config_dst = os.path.join(exp_dir, "config.json")
    if not os.path.isfile(config_dst):
        file_exists(config_src, f"RVC config ({VERSION}/{SAMPLE_RATE}.json)")
        shutil.copy2(config_src, config_dst)

    # Step 3a: Preprocess audio
    print("  Preprocessing audio...")
    run_rvc([
        "infer/modules/train/preprocess.py",
        training_audio_dir,
        SAMPLE_RATE_INT,
        "4",
        f"logs/{EXP_NAME}",
        "False",
        "3.0",
    ])

    # Step 3b: Extract F0 (pitch)
    print("  Extracting F0 (pitch)...")
    run_rvc([
        "infer/modules/train/extract/extract_f0_print.py",
        f"logs/{EXP_NAME}",
        "4",
        "rmvpe",
    ])

    # Step 3c: Extract HuBERT features
    print("  Extracting HuBERT features...")
    run_rvc([
        "infer/modules/train/extract_feature_print.py",
        "mps",    # device
        "1",      # n_parts
        "0",      # part_idx
        "0",      # gpu_id
        f"logs/{EXP_NAME}",
        VERSION,
        "False",  # is_half (must be False for MPS)
    ])

    # Step 3d: Write filelist for training
    gt_wavs_dir = os.path.join(exp_dir, "0_gt_wavs")
    feature_dir = os.path.join(exp_dir, "3_feature768" if VERSION == "v2" else "3_feature256")
    f0_dir = os.path.join(exp_dir, "2a_f0")
    f0nsf_dir = os.path.join(exp_dir, "2b-f0nsf")

    filelist_path = os.path.join(exp_dir, "filelist.txt")
    if not os.path.isfile(filelist_path):
        print("  Generating filelist...")
        entries = []
        for wav_name in sorted(os.listdir(gt_wavs_dir)):
            base = os.path.splitext(wav_name)[0]
            gt = os.path.join(gt_wavs_dir, wav_name)
            feat = os.path.join(feature_dir, base + ".npy")
            f0 = os.path.join(f0_dir, base + ".wav.npy")
            f0nsf = os.path.join(f0nsf_dir, base + ".wav.npy")
            if all(os.path.exists(p) for p in [gt, feat, f0, f0nsf]):
                entries.append(f"{gt}|{feat}|{f0}|{f0nsf}|0")
        with open(filelist_path, "w") as f:
            f.write("\n".join(entries))
        print(f"  Filelist: {len(entries)} entries")

    # Step 3e: Train the model
    print(f"  Training model ({TOTAL_EPOCHS} epochs)... This will take a while.")
    pretrained_g = os.path.join("assets", "pretrained_v2", f"f0G{SAMPLE_RATE}.pth")
    pretrained_d = os.path.join("assets", "pretrained_v2", f"f0D{SAMPLE_RATE}.pth")

    run_rvc([
        "infer/modules/train/train.py",
        "-e", EXP_NAME,
        "-sr", SAMPLE_RATE,
        "-f0", "1",
        "-bs", BATCH_SIZE,
        "-te", TOTAL_EPOCHS,
        "-se", SAVE_EVERY,
        "-pg", pretrained_g,
        "-pd", pretrained_d,
        "-l", "1",   # save only latest
        "-c", "0",   # no GPU cache (MPS)
        "-sw", "1",  # save weights
        "-v", VERSION,
    ])

    # Step 3f: Build FAISS index
    print("  Building FAISS index...")
    run_rvc(["-c", f"""
import os, numpy as np, faiss

exp_dir = "logs/{EXP_NAME}"
feature_dir = os.path.join(exp_dir, "3_feature768")

npys = []
for name in sorted(os.listdir(feature_dir)):
    if name.endswith('.npy'):
        npys.append(np.load(os.path.join(feature_dir, name)))

big_npy = np.concatenate(npys, 0)
np.random.shuffle(big_npy)

n_ivf = min(int(16 * np.sqrt(big_npy.shape[0])), big_npy.shape[0] // 39)
n_ivf = max(n_ivf, 1)

index = faiss.index_factory(768, f"IVF{{n_ivf}},Flat")
index.train(big_npy)

for i in range(0, big_npy.shape[0], 8192):
    index.add(big_npy[i:i+8192])

index_path = os.path.join(exp_dir, f"added_IVF{{n_ivf}}_Flat_nprobe_1_{EXP_NAME}_{VERSION}.index")
faiss.write_index(index, index_path)
print(f"  Index saved: {{index_path}}")
"""])

    if not os.path.isfile(weights_path):
        # Check if weights were saved in logs instead
        log_weights = glob.glob(os.path.join(exp_dir, f"{EXP_NAME}_*.pth"))
        if log_weights:
            os.makedirs(os.path.dirname(weights_path), exist_ok=True)
            shutil.copy2(log_weights[-1], weights_path)
            print(f"  Copied weights to: {weights_path}")
        else:
            print("  WARNING: Model weights not found after training.")
            print("  Check the training output above for errors.")
            sys.exit(1)

    print(f"  Model ready: {weights_path}")
    return weights_path


# ─── Step 4: Convert vocals using trained model ─────────────────────────────

def step4_convert(vocals_path):
    step("Step 4: Converting vocals with trained voice model")

    converted_path = os.path.join(BASE_DIR, "converted_vocals.wav")

    if output_ready(converted_path):
        print(f"  Already converted: {converted_path}")
        return converted_path

    # Note: FAISS index skipped — faiss-cpu 1.7.3 segfaults on Apple Silicon.
    # Quality impact is minimal.
    print("  Running inference (CPU, no FAISS index)...")

    run_rvc([
        "tools/infer_cli.py",
        "--model_name", f"{EXP_NAME}.pth",
        "--input_path", vocals_path,
        "--opt_path", converted_path,
        "--index_path", "none",
        "--f0up_key", str(PITCH_SHIFT),
        "--f0method", "pm",
        "--index_rate", "0.0",
        "--filter_radius", "3",
        "--resample_sr", "0",
        "--rms_mix_rate", "0.25",
        "--protect", "0.33",
        "--device", "cpu",
    ])

    file_exists(converted_path, "Converted vocals")
    print(f"  Converted vocals: {converted_path}")
    return converted_path


# ─── Step 5: Merge vocals + instrumental ─────────────────────────────────────

def step5_merge(converted_vocals, instrumental_path):
    step("Step 5: Merging converted vocals + instrumental")

    if output_ready(FINAL_OUTPUT):
        print(f"  Already merged: {FINAL_OUTPUT}")
        return FINAL_OUTPUT

    run([
        "ffmpeg", "-y",
        "-i", converted_vocals,
        "-i", instrumental_path,
        "-filter_complex",
        f"[0:a]volume={VOCAL_VOLUME}[v];"
        f"[1:a]volume={INSTRUMENTAL_VOLUME}[i];"
        f"[v][i]amix=inputs=2:duration=longest",
        "-b:a", "192k",
        FINAL_OUTPUT,
    ])

    file_exists(FINAL_OUTPUT, "Final output")
    print(f"  Final output: {FINAL_OUTPUT}")
    return FINAL_OUTPUT


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Voice Cover Pipeline")
    parser.add_argument(
        "--from-step", type=int, default=1, choices=[1, 2, 3, 4, 5],
        help="Resume from this step (1=separate, 2=setup RVC, 3=train, 4=convert, 5=merge)"
    )
    args = parser.parse_args()
    start = args.from_step

    print("\n  Voice Cover Pipeline")
    print("  ====================")
    print(f"  Voice sample:  {VOICE_SAMPLE}")
    print(f"  Target song:   {TARGET_SONG}")
    print(f"  Pitch shift:   {PITCH_SHIFT} semitones")
    print(f"  Output:        {FINAL_OUTPUT}")
    if start > 1:
        print(f"  Resuming from: step {start}")

    # Verify inputs exist
    file_exists(VOICE_SAMPLE, "Voice sample")
    file_exists(TARGET_SONG, "Target song")

    # Paths for steps that might be skipped
    vocals_path = os.path.join(SEPARATED_DIR, "vocals.wav")
    instrumental_path = os.path.join(SEPARATED_DIR, "no_vocals.wav")
    converted_path = os.path.join(BASE_DIR, "converted_vocals.wav")

    # Run pipeline from requested step
    if start <= 1:
        vocals_path, instrumental_path = step1_separate()
    if start <= 2:
        step2_setup_rvc()
    if start <= 3:
        step3_train()
    if start <= 4:
        converted_path = step4_convert(vocals_path)
    if start <= 5:
        step5_merge(converted_path, instrumental_path)

    step("DONE!")
    print(f"  Your voice cover is ready: {FINAL_OUTPUT}")
    print(f"  Play it:  open {FINAL_OUTPUT}")
    print()


if __name__ == "__main__":
    main()
