"""
Component / flow tests for the voice cover pipeline.

These tests verify skip-logic for each step and the full pipeline flow
with --from-step. All subprocess.run calls are mocked -- nothing is
actually executed.
"""

import os
import sys
from unittest.mock import patch, MagicMock, call

import pytest

import voice_cover


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_subprocess_success(*args, **kwargs):
    """A side_effect that always returns returncode=0."""
    return MagicMock(returncode=0)


# ---------------------------------------------------------------------------
# Step 1: skip if output files already exist
# ---------------------------------------------------------------------------

class TestStep1Skip:
    def test_skips_when_vocals_and_instrumental_exist(self, tmp_path):
        sep_dir = tmp_path / "separated" / "htdemucs" / "eliad_yom_huledet"
        sep_dir.mkdir(parents=True)
        vocals = sep_dir / "vocals.wav"
        instrumental = sep_dir / "no_vocals.wav"
        vocals.write_text("audio")
        instrumental.write_text("audio")

        with patch.object(voice_cover, "SEPARATED_DIR", str(sep_dir)):
            with patch("voice_cover.subprocess.run") as mock_run:
                v, i = voice_cover.step1_separate()
                mock_run.assert_not_called()
                assert v == str(vocals)
                assert i == str(instrumental)

    @patch("voice_cover.subprocess.run", side_effect=_mock_subprocess_success)
    def test_runs_demucs_when_outputs_missing(self, mock_run, tmp_path):
        sep_dir = tmp_path / "separated" / "htdemucs" / "eliad_yom_huledet"
        sep_dir.mkdir(parents=True)

        # Create the required input files
        target = tmp_path / "target.mp3"
        target.write_text("music")
        demucs_bin = tmp_path / "demucs"
        demucs_bin.write_text("bin")

        # After run() completes, the output files should "appear"
        vocals = sep_dir / "vocals.wav"
        instrumental = sep_dir / "no_vocals.wav"

        def create_outputs(*args, **kwargs):
            vocals.write_text("audio")
            instrumental.write_text("audio")
            return MagicMock(returncode=0)

        mock_run.side_effect = create_outputs

        with patch.object(voice_cover, "SEPARATED_DIR", str(sep_dir)), \
             patch.object(voice_cover, "TARGET_SONG", str(target)), \
             patch.object(voice_cover, "DEMUCS_BIN", str(demucs_bin)), \
             patch.object(voice_cover, "BASE_DIR", str(tmp_path)):
            v, i = voice_cover.step1_separate()
            assert mock_run.call_count == 1


# ---------------------------------------------------------------------------
# Step 2: skip if venv already set up
# ---------------------------------------------------------------------------

class TestStep2Skip:
    def test_skips_clone_and_deps_when_already_setup(self, tmp_path):
        rvc_dir = tmp_path / "RVC"
        rvc_dir.mkdir()
        venv_dir = rvc_dir / ".venv"
        venv_dir.mkdir()
        (venv_dir / "bin").mkdir()
        rvc_python = venv_dir / "bin" / "python"
        rvc_python.write_text("python")

        deps_marker = venv_dir / ".deps_installed"
        deps_marker.write_text("done")

        # Pretrained models exist
        hubert_dir = rvc_dir / "assets" / "hubert"
        hubert_dir.mkdir(parents=True)
        (hubert_dir / "hubert_base.pt").write_text("model")

        with patch.object(voice_cover, "RVC_DIR", str(rvc_dir)), \
             patch.object(voice_cover, "RVC_VENV", str(venv_dir)), \
             patch.object(voice_cover, "RVC_PYTHON", str(rvc_python)), \
             patch("voice_cover.subprocess.run") as mock_run:
            voice_cover.step2_setup_rvc()
            # No subprocess calls needed -- everything is already set up
            mock_run.assert_not_called()

    @patch("voice_cover.subprocess.run", side_effect=_mock_subprocess_success)
    def test_clones_repo_when_rvc_dir_missing(self, mock_run, tmp_path):
        rvc_dir = tmp_path / "RVC_not_here"
        venv_dir = rvc_dir / ".venv"
        rvc_python = venv_dir / "bin" / "python"

        # After clone, the directory and files should "appear"
        def side_effect_fn(cmd, **kwargs):
            if "clone" in cmd:
                rvc_dir.mkdir(parents=True)
                venv_dir.mkdir(parents=True)
                (venv_dir / "bin").mkdir(parents=True)
                rvc_python.write_text("python")
            return MagicMock(returncode=0)

        mock_run.side_effect = side_effect_fn

        # We still need the deps marker not to exist, and hubert to exist (to
        # avoid downloading models). We patch heavily to avoid deep side effects.
        with patch.object(voice_cover, "RVC_DIR", str(rvc_dir)), \
             patch.object(voice_cover, "RVC_VENV", str(venv_dir)), \
             patch.object(voice_cover, "RVC_PYTHON", str(rvc_python)), \
             patch.object(voice_cover, "BASE_DIR", str(tmp_path)), \
             patch.object(voice_cover, "RVC_BASE_PYTHON", sys.executable), \
             patch("builtins.open", MagicMock()), \
             patch("voice_cover.run_rvc"):
            # This will attempt clone + venv creation + deps install.
            # We just verify that subprocess.run was called (i.e. not skipped).
            try:
                voice_cover.step2_setup_rvc()
            except Exception:
                pass
            assert mock_run.call_count >= 1


# ---------------------------------------------------------------------------
# Step 3: skip if weights already exist
# ---------------------------------------------------------------------------

class TestStep3Skip:
    def test_skips_when_weights_exist(self, tmp_path):
        rvc_dir = tmp_path / "RVC"
        weights_dir = rvc_dir / "assets" / "weights"
        weights_dir.mkdir(parents=True)
        weights_file = weights_dir / "may_voice.pth"
        weights_file.write_text("model weights")

        with patch.object(voice_cover, "RVC_DIR", str(rvc_dir)), \
             patch("voice_cover.subprocess.run") as mock_run:
            result = voice_cover.step3_train()
            mock_run.assert_not_called()
            assert result == str(weights_file)


# ---------------------------------------------------------------------------
# Step 4: skip if converted_vocals already exists
# ---------------------------------------------------------------------------

class TestStep4Skip:
    def test_skips_when_converted_exists(self, tmp_path):
        converted = tmp_path / "converted_vocals.wav"
        converted.write_text("converted audio data")

        with patch.object(voice_cover, "BASE_DIR", str(tmp_path)), \
             patch("voice_cover.subprocess.run") as mock_run:
            result = voice_cover.step4_convert("/some/vocals.wav")
            mock_run.assert_not_called()
            assert result == str(converted)

    @patch("voice_cover.subprocess.run", side_effect=_mock_subprocess_success)
    def test_runs_inference_when_missing(self, mock_run, tmp_path):
        converted = tmp_path / "converted_vocals.wav"

        # After run, create the file
        def create_output(*args, **kwargs):
            converted.write_text("audio")
            return MagicMock(returncode=0)

        mock_run.side_effect = create_output

        with patch.object(voice_cover, "BASE_DIR", str(tmp_path)), \
             patch.object(voice_cover, "RVC_DIR", str(tmp_path)), \
             patch.object(voice_cover, "RVC_VENV", str(tmp_path / ".venv")), \
             patch.object(voice_cover, "RVC_PYTHON", "/usr/bin/python3"):
            result = voice_cover.step4_convert("/some/vocals.wav")
            assert mock_run.call_count >= 1


# ---------------------------------------------------------------------------
# Step 5: skip if final_output already exists
# ---------------------------------------------------------------------------

class TestStep5Skip:
    def test_skips_when_final_output_exists(self, tmp_path):
        final = tmp_path / "final_output.mp3"
        final.write_text("final audio")

        with patch.object(voice_cover, "FINAL_OUTPUT", str(final)), \
             patch("voice_cover.subprocess.run") as mock_run:
            result = voice_cover.step5_merge("/vocals.wav", "/instrumental.wav")
            mock_run.assert_not_called()
            assert result == str(final)

    @patch("voice_cover.subprocess.run", side_effect=_mock_subprocess_success)
    def test_runs_ffmpeg_when_missing(self, mock_run, tmp_path):
        final = tmp_path / "final_output.mp3"

        def create_output(*args, **kwargs):
            final.write_text("mixed")
            return MagicMock(returncode=0)

        mock_run.side_effect = create_output

        with patch.object(voice_cover, "FINAL_OUTPUT", str(final)):
            result = voice_cover.step5_merge("/vocals.wav", "/instrumental.wav")
            assert mock_run.call_count == 1
            # Verify ffmpeg is invoked
            cmd = mock_run.call_args[0][0]
            assert cmd[0] == "ffmpeg"


# ---------------------------------------------------------------------------
# Full pipeline flow with --from-step
# ---------------------------------------------------------------------------

class TestPipelineFlow:
    """Test the main() function with various --from-step values."""

    def _run_main_with_step(self, step_num, mocks):
        """Helper to invoke main() with --from-step and all steps mocked."""
        argv = ["voice_cover.py"]
        if step_num > 1:
            argv += ["--from-step", str(step_num)]

        with patch("sys.argv", argv):
            with patch("voice_cover.file_exists"):
                with patch("voice_cover.step") as mock_step:
                    voice_cover.main()

    @patch("voice_cover.step5_merge")
    @patch("voice_cover.step4_convert", return_value="/converted.wav")
    @patch("voice_cover.step3_train")
    @patch("voice_cover.step2_setup_rvc")
    @patch("voice_cover.step1_separate", return_value=("/v.wav", "/i.wav"))
    def test_full_pipeline_calls_all_steps(self, s1, s2, s3, s4, s5):
        self._run_main_with_step(1, [s1, s2, s3, s4, s5])
        s1.assert_called_once()
        s2.assert_called_once()
        s3.assert_called_once()
        s4.assert_called_once()
        s5.assert_called_once()

    @patch("voice_cover.step5_merge")
    @patch("voice_cover.step4_convert", return_value="/converted.wav")
    @patch("voice_cover.step3_train")
    @patch("voice_cover.step2_setup_rvc")
    @patch("voice_cover.step1_separate", return_value=("/v.wav", "/i.wav"))
    def test_resume_from_step_3(self, s1, s2, s3, s4, s5):
        self._run_main_with_step(3, [s1, s2, s3, s4, s5])
        s1.assert_not_called()
        s2.assert_not_called()
        s3.assert_called_once()
        s4.assert_called_once()
        s5.assert_called_once()

    @patch("voice_cover.step5_merge")
    @patch("voice_cover.step4_convert", return_value="/converted.wav")
    @patch("voice_cover.step3_train")
    @patch("voice_cover.step2_setup_rvc")
    @patch("voice_cover.step1_separate", return_value=("/v.wav", "/i.wav"))
    def test_resume_from_step_4(self, s1, s2, s3, s4, s5):
        self._run_main_with_step(4, [s1, s2, s3, s4, s5])
        s1.assert_not_called()
        s2.assert_not_called()
        s3.assert_not_called()
        s4.assert_called_once()
        s5.assert_called_once()

    @patch("voice_cover.step5_merge")
    @patch("voice_cover.step4_convert", return_value="/converted.wav")
    @patch("voice_cover.step3_train")
    @patch("voice_cover.step2_setup_rvc")
    @patch("voice_cover.step1_separate", return_value=("/v.wav", "/i.wav"))
    def test_resume_from_step_5(self, s1, s2, s3, s4, s5):
        self._run_main_with_step(5, [s1, s2, s3, s4, s5])
        s1.assert_not_called()
        s2.assert_not_called()
        s3.assert_not_called()
        s4.assert_not_called()
        s5.assert_called_once()

    @patch("voice_cover.step5_merge")
    @patch("voice_cover.step4_convert", return_value="/converted.wav")
    @patch("voice_cover.step3_train")
    @patch("voice_cover.step2_setup_rvc")
    @patch("voice_cover.step1_separate", return_value=("/v.wav", "/i.wav"))
    def test_step4_receives_correct_vocals_path(self, s1, s2, s3, s4, s5):
        """When running from step 1, step4 should receive the path from step1."""
        self._run_main_with_step(1, [s1, s2, s3, s4, s5])
        s4.assert_called_once_with("/v.wav")

    @patch("voice_cover.step5_merge")
    @patch("voice_cover.step4_convert", return_value="/converted.wav")
    @patch("voice_cover.step3_train")
    @patch("voice_cover.step2_setup_rvc")
    @patch("voice_cover.step1_separate", return_value=("/v.wav", "/i.wav"))
    def test_step5_receives_correct_paths(self, s1, s2, s3, s4, s5):
        """step5 should receive converted vocals + instrumental path."""
        self._run_main_with_step(1, [s1, s2, s3, s4, s5])
        s5.assert_called_once_with("/converted.wav", "/i.wav")

    @patch("voice_cover.step5_merge")
    @patch("voice_cover.step4_convert", return_value="/converted.wav")
    @patch("voice_cover.step3_train")
    @patch("voice_cover.step2_setup_rvc")
    @patch("voice_cover.step1_separate", return_value=("/v.wav", "/i.wav"))
    def test_resume_from_step_5_uses_default_paths(self, s1, s2, s3, s4, s5):
        """When resuming from step 5, default paths should be used."""
        self._run_main_with_step(5, [s1, s2, s3, s4, s5])
        # step5 is called with the default paths (from module constants)
        args = s5.call_args[0]
        converted = args[0]
        instrumental = args[1]
        assert "converted_vocals.wav" in converted
        assert "no_vocals.wav" in instrumental
