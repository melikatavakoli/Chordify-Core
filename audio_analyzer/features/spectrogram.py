from dataclasses import dataclass

import librosa
import numpy as np


@dataclass
class SpectrogramConfig:
    n_fft: int = 4096
    hop_length: int = 512
    win_length: int | None = None
    window: str = "hann"
    center: bool = True
    pad_mode: str = "constant"


def validate_spectrogram_input(
    audio: np.ndarray,
    sample_rate: int,
) -> None:
    """
    Validate audio input before spectrogram extraction.
    """

    if not isinstance(audio, np.ndarray):
        raise TypeError("Audio must be a NumPy array.")

    if audio.ndim != 1:
        raise ValueError("Audio must be a mono signal.")

    if audio.size == 0:
        raise ValueError("Audio cannot be empty.")

    if not np.isfinite(audio).all():
        raise ValueError("Audio contains invalid values.")

    if not isinstance(sample_rate, (int, np.integer)):
        raise TypeError("Sample rate must be an integer.")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")


def validate_spectrogram_config(
    config: SpectrogramConfig,
) -> None:
    """
    Validate spectrogram configuration.
    """

    if config.n_fft <= 0:
        raise ValueError("n_fft must be positive.")

    if config.hop_length <= 0:
        raise ValueError("hop_length must be positive.")

    if config.win_length is not None:

        if config.win_length <= 0:
            raise ValueError("win_length must be positive.")

        if config.win_length > config.n_fft:
            raise ValueError(
                "win_length cannot exceed n_fft."
            )

    if config.center and config.pad_mode not in {
        "constant",
        "reflect",
        "symmetric",
        "edge",
        "wrap",
        "linear_ramp",
    }:
        raise ValueError("Unsupported padding mode.")


def extract_spectrogram(
    audio: np.ndarray,
    sample_rate: int,
    config: SpectrogramConfig | None = None,
) -> dict:
    """
    Extract magnitude and power spectrogram from audio.
    """

    if config is None:
        config = SpectrogramConfig()

    validate_spectrogram_input(
        audio=audio,
        sample_rate=sample_rate,
    )

    validate_spectrogram_config(config)

    audio = np.asarray(
        audio,
        dtype=np.float32,
    )

    stft_result = librosa.stft(
        y=audio,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
        window=config.window,
        center=config.center,
        pad_mode=config.pad_mode,
    )

    magnitude = np.abs(stft_result)

    power = magnitude ** 2

    frequencies = librosa.fft_frequencies(
        sr=sample_rate,
        n_fft=config.n_fft,
    )

    times = librosa.frames_to_time(
        np.arange(magnitude.shape[1]),
        sr=sample_rate,
        hop_length=config.hop_length,
    )

    return {
        "magnitude": magnitude.astype(np.float32),
        "power": power.astype(np.float32),
        "frequencies": frequencies.astype(np.float32),
        "times": times.astype(np.float32),
        "sample_rate": sample_rate,
        "n_fft": config.n_fft,
        "hop_length": config.hop_length,
        "number_of_frequency_bins": magnitude.shape[0],
        "number_of_frames": magnitude.shape[1],
    }