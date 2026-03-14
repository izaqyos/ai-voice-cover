"""
Unit tests for voice_cover.py helper functions and configuration.
"""

import os
import sys
import subprocess
from unittest.mock import patch, MagicMock, call

import pytest

import voice_cover


# ---------------------------------------------------------------------------
# output_ready()
# ---------------------------------------------------------------------------

class TestOutputReady:
    def test_returns_true_for_existing_nonempty_file(self, tmp_path):
        f = tmp_path / "song.mp3"
        f.write_text("audio data")
        assert voice_cover.output_ready(str(f)) is True

    def test_returns_false_for_missing_file(self, tmp_path):
        missing = tmp_path / "does_not_exist.mp3"
        assert voice_cover.output_ready(str(missing)) is False

    def test_returns_false_for_empty_file(self, tmp_path):
        f = tmp_path / "empty.mp3"
        f.write_text("")
        assert voice_cover.output_ready(str(f)) is False

    def test_returns_false_for_directory(self, tmp_path):
        d = tmp_path / "subdir"
        d.mkdir()
        assert voice_cover.output_ready(str(d)) is False


# ---------------------------------------------------------------------------
# file_exists()
# ---------------------------------------------------------------------------

class TestFileExists:
    def test_passes_silently_when_file_exists(self, tmp_path):
        f = tmp_path / "real.wav"
        f.write_text("data")
        # Should not raise or exit
        voice_cover.file_exists(str(f), "Test file")

    def test_calls_sys_exit_when_file_missing(self, tmp_path):
        missing = tmp_path / "nope.wav"
        with pytest.raises(SystemExit) as exc_info:
            voice_cover.file_exists(str(missing), "Missing file")
        assert exc_info.value.code == 1

    def test_calls_sys_exit_for_directory(self, tmp_path):
        d = tmp_path / "adir"
        d.mkdir()
        with pytest.raises(SystemExit):
            voice_cover.file_exists(str(d), "Should be a file")


# ---------------------------------------------------------------------------
# step()
# ---------------------------------------------------------------------------

class TestStep:
    def test_prints_without_error(self, capsys):
        voice_cover.step("Hello world")
        captured = capsys.readouterr()
        assert "Hello world" in captured.out
        assert "=" in captured.out


# ---------------------------------------------------------------------------
# run()
# ---------------------------------------------------------------------------

class TestRun:
    @patch("voice_cover.subprocess.run")
    def test_success(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        voice_cover.run(["echo", "hi"])
        mock_run.assert_called_once_with(["echo", "hi"], cwd=None, env=None)

    @patch("voice_cover.subprocess.run")
    def test_passes_cwd_and_env(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        env = {"FOO": "bar"}
        voice_cover.run(["ls"], cwd="/tmp", env=env)
        mock_run.assert_called_once_with(["ls"], cwd="/tmp", env=env)

    @patch("voice_cover.subprocess.run")
    def test_failure_exits(self, mock_run):
        mock_run.return_value = MagicMock(returncode=1)
        with pytest.raises(SystemExit) as exc_info:
            voice_cover.run(["false"])
        assert exc_info.value.code == 1

    @patch("voice_cover.subprocess.run")
    def test_accepts_string_command(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        voice_cover.run("echo hi")
        mock_run.assert_called_once_with("echo hi", cwd=None, env=None)


# ---------------------------------------------------------------------------
# run_rvc()
# ---------------------------------------------------------------------------

class TestRunRvc:
    @patch("voice_cover.subprocess.run")
    def test_sets_correct_env_vars(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        voice_cover.run_rvc(["some_script.py"])

        assert mock_run.call_count == 1
        _, kwargs = mock_run.call_args
        env = kwargs["env"]
        assert env["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"
        assert env["PYTHONDONTWRITEBYTECODE"] == "1"

    @patch("voice_cover.subprocess.run")
    def test_uses_rvc_python(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        voice_cover.run_rvc(["my_script.py", "--flag"])

        args, kwargs = mock_run.call_args
        cmd = args[0]
        assert cmd[0] == voice_cover.RVC_PYTHON
        assert "my_script.py" in cmd
        assert "--flag" in cmd

    @patch("voice_cover.subprocess.run")
    def test_defaults_cwd_to_rvc_dir(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        voice_cover.run_rvc(["x.py"])

        _, kwargs = mock_run.call_args
        assert kwargs["cwd"] == voice_cover.RVC_DIR

    @patch("voice_cover.subprocess.run")
    def test_custom_cwd(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        voice_cover.run_rvc(["x.py"], cwd="/custom/path")

        _, kwargs = mock_run.call_args
        assert kwargs["cwd"] == "/custom/path"

    @patch("voice_cover.subprocess.run")
    def test_rvc_venv_bin_in_path(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        voice_cover.run_rvc(["x.py"])

        _, kwargs = mock_run.call_args
        env = kwargs["env"]
        rvc_bin = os.path.join(voice_cover.RVC_VENV, "bin")
        assert env["PATH"].startswith(rvc_bin)


# ---------------------------------------------------------------------------
# main() argument parsing
# ---------------------------------------------------------------------------

class TestMainArgParsing:
    @patch("voice_cover.file_exists")
    @patch("voice_cover.step1_separate")
    @patch("voice_cover.step2_setup_rvc")
    @patch("voice_cover.step3_train")
    @patch("voice_cover.step4_convert")
    @patch("voice_cover.step5_merge")
    @patch("voice_cover.step")
    def test_default_starts_at_step_1(
        self, mock_step, mock_s5, mock_s4, mock_s3, mock_s2, mock_s1, mock_fe
    ):
        mock_s1.return_value = ("/vocals.wav", "/no_vocals.wav")
        mock_s4.return_value = "/converted.wav"
        with patch("sys.argv", ["voice_cover.py"]):
            voice_cover.main()
        mock_s1.assert_called_once()
        mock_s2.assert_called_once()
        mock_s3.assert_called_once()

    @patch("voice_cover.file_exists")
    @patch("voice_cover.step1_separate")
    @patch("voice_cover.step2_setup_rvc")
    @patch("voice_cover.step3_train")
    @patch("voice_cover.step4_convert")
    @patch("voice_cover.step5_merge")
    @patch("voice_cover.step")
    def test_from_step_4_skips_earlier_steps(
        self, mock_step, mock_s5, mock_s4, mock_s3, mock_s2, mock_s1, mock_fe
    ):
        mock_s4.return_value = "/converted.wav"
        with patch("sys.argv", ["voice_cover.py", "--from-step", "4"]):
            voice_cover.main()
        mock_s1.assert_not_called()
        mock_s2.assert_not_called()
        mock_s3.assert_not_called()
        mock_s4.assert_called_once()
        mock_s5.assert_called_once()

    def test_invalid_step_rejected(self):
        with patch("sys.argv", ["voice_cover.py", "--from-step", "6"]):
            with pytest.raises(SystemExit):
                voice_cover.main()

    def test_zero_step_rejected(self):
        with patch("sys.argv", ["voice_cover.py", "--from-step", "0"]):
            with pytest.raises(SystemExit):
                voice_cover.main()


# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

class TestConfiguration:
    def test_sample_rate_in_valid_set(self):
        assert voice_cover.SAMPLE_RATE in ("32k", "40k", "48k")

    def test_sample_rate_int_matches(self):
        expected = {"32k": "32000", "40k": "40000", "48k": "48000"}
        assert voice_cover.SAMPLE_RATE_INT == expected[voice_cover.SAMPLE_RATE]

    def test_version_is_known(self):
        assert voice_cover.VERSION in ("v1", "v2")

    def test_pitch_shift_is_integer(self):
        assert isinstance(voice_cover.PITCH_SHIFT, int)

    def test_vocal_volume_positive(self):
        assert voice_cover.VOCAL_VOLUME > 0

    def test_instrumental_volume_positive(self):
        assert voice_cover.INSTRUMENTAL_VOLUME > 0

    def test_base_dir_is_absolute(self):
        assert os.path.isabs(voice_cover.BASE_DIR)

    def test_rvc_repo_is_url(self):
        assert voice_cover.RVC_REPO.startswith("https://")

    def test_batch_size_is_numeric_string(self):
        assert voice_cover.BATCH_SIZE.isdigit()

    def test_total_epochs_is_numeric_string(self):
        assert voice_cover.TOTAL_EPOCHS.isdigit()
