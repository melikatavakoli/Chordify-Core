import numpy as np
import pytest
import soundfile as sf

from audio_analyzer.core.loader import load_audio


def create_test_audio(tmp_path):
    sample_rate = 44100
    duration = 2

    audio = np.zeros(
        sample_rate * duration,
        dtype=np.float32,
    )

    file_path = tmp_path / "test.wav"

    sf.write(
        file_path,
        audio,
        sample_rate,
    )

    return file_path


def test_load_audio_success(tmp_path):
    file_path = create_test_audio(tmp_path)

    result = load_audio(str(file_path))

    assert result["sample_rate"] == 44100
    assert result["duration"] == pytest.approx(2.0)
    assert result["channels"] == 1
    assert result["format"] == ".wav"


def test_load_audio_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_audio("nonexistent.wav")


def test_load_audio_invalid_format(tmp_path):
    file_path = tmp_path / "test.txt"
    file_path.write_text("invalid")

    with pytest.raises(ValueError):
        load_audio(str(file_path))


def test_load_audio_empty_file(tmp_path):
    file_path = tmp_path / "empty.wav"

    sf.write(
        file_path,
        np.array([], dtype=np.float32),
        44100,
    )

    with pytest.raises(ValueError):
        load_audio(str(file_path))