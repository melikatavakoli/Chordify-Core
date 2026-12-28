from pathlib import Path

import librosa
import numpy as np


SUPPORTED_FORMATS = {
    ".mp3",
    ".wav",
    ".flac",
    ".ogg",
}


def load_audio(file_path: str) -> dict:
    """
    Load an audio file and extract its basic information.

    Args:
        file_path: Path to the audio file.

    Returns:
        Dictionary containing audio data and metadata.
    """

    path = Path(file_path)

    # Validate file existence
    if not path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {file_path}"
        )

    # Validate file format
    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported audio format: {path.suffix}"
        )

    # Load audio file
    audio, sample_rate = librosa.load(
        path,
        sr=None,
        mono=True,
        dtype=np.float32,
    )

    # Validate audio data
    if audio.size == 0:
        raise ValueError("Audio file is empty.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains invalid values.")

    # Calculate duration
    duration = librosa.get_duration(
        y=audio,
        sr=sample_rate,
    )

    return {
        "audio": audio,
        "sample_rate": sample_rate,
        "duration": duration,
        "channels": 1,
        "format": path.suffix.lower(),
    }