from dataclasses import dataclass

import librosa
import numpy as np


PITCH_CLASSES = (
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
)


@dataclass
class ChromaConfig:
    norm: float = 2.0


def validate_chroma_input(
    power_spectrogram: np.ndarray,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
) -> None:
    """
    Validate power spectrogram input.
    """

    if not isinstance(power_spectrogram, np.ndarray):
        raise TypeError("Power spectrogram must be a NumPy array.")

    if power_spectrogram.ndim != 2:
        raise ValueError("Power spectrogram must be a 2D array.")

    if power_spectrogram.shape[0] == 0:
        raise ValueError("Power spectrogram cannot have zero frequency bins.")

    if power_spectrogram.shape[1] == 0:
        raise ValueError("Power spectrogram cannot have zero frames.")

    if not np.isfinite(power_spectrogram).all():
        raise ValueError("Power spectrogram contains invalid values.")

    if np.any(power_spectrogram < 0):
        raise ValueError("Power spectrogram cannot contain negative values.")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    if n_fft <= 0:
        raise ValueError("n_fft must be positive.")

    if hop_length <= 0:
        raise ValueError("hop_length must be positive.")


def extract_chroma(
    power_spectrogram: np.ndarray,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    config: ChromaConfig | None = None,
) -> dict:
    """
    Extract 12-dimensional chroma features from a power spectrogram.
    """

    if config is None:
        config = ChromaConfig()

    validate_chroma_input(
        power_spectrogram=power_spectrogram,
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
    )

    if config.norm <= 0:
        raise ValueError("Chroma normalization value must be positive.")

    chroma = librosa.feature.chroma_stft(
        S=power_spectrogram,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        norm=config.norm,
        tuning=None,
    )

    chroma = np.asarray(chroma, dtype=np.float32)

    return {
        "chroma": chroma,
        "pitch_classes": PITCH_CLASSES,
        "number_of_pitch_classes": len(PITCH_CLASSES),
        "number_of_frames": chroma.shape[1],
        "sample_rate": sample_rate,
        "hop_length": hop_length,
    }