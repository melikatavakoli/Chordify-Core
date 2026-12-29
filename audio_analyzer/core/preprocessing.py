from dataclasses import dataclass

import librosa
import numpy as np


@dataclass
class PreprocessingConfig:
    """
    Configuration for audio preprocessing.
    """

    target_sample_rate: int | None = 22050

    normalize: bool = True

    trim_silence: bool = True

    top_db: float = 40.0

    target_peak: float = 0.95


def validate_audio(audio: np.ndarray) -> None:
    """
    Validate audio data before processing.
    """

    if not isinstance(audio, np.ndarray):
        raise TypeError("Audio must be a NumPy array.")

    if audio.ndim != 1:
        raise ValueError("Audio must be mono.")

    if audio.size == 0:
        raise ValueError("Audio data is empty.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains invalid values.")


def resample_audio(
    audio: np.ndarray,
    original_sample_rate: int,
    target_sample_rate: int,
) -> np.ndarray:
    """
    Resample audio to the target sample rate.
    """

    if original_sample_rate <= 0:
        raise ValueError("Original sample rate must be positive.")

    if target_sample_rate <= 0:
        raise ValueError("Target sample rate must be positive.")

    if original_sample_rate == target_sample_rate:
        return audio

    return librosa.resample(
        audio,
        orig_sr=original_sample_rate,
        target_sr=target_sample_rate,
    )


def normalize_audio(
    audio: np.ndarray,
    target_peak: float = 0.95,
) -> np.ndarray:
    """
    Normalize audio based on its peak amplitude.
    """

    if not 0 < target_peak <= 1:
        raise ValueError("Target peak must be between 0 and 1.")

    peak = np.max(np.abs(audio))

    if peak == 0:
        return audio.copy()

    normalized_audio = audio / peak

    normalized_audio *= target_peak

    return normalized_audio.astype(np.float32)


def trim_silence(
    audio: np.ndarray,
    sample_rate: int,
    top_db: float = 40.0,
) -> tuple[np.ndarray, int, int]:
    """
    Remove leading and trailing low-energy sections.

    Returns:
        Trimmed audio, start sample, end sample.
    """

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    if top_db <= 0:
        raise ValueError("top_db must be positive.")

    trimmed_audio, index = librosa.effects.trim(
        audio,
        top_db=top_db,
    )

    start_sample = int(index[0])
    end_sample = int(index[1])

    return trimmed_audio, start_sample, end_sample


def preprocess_audio(
    audio_data: dict,
    config: PreprocessingConfig | None = None,
) -> dict:
    """
    Apply preprocessing operations to loaded audio.
    """

    if config is None:
        config = PreprocessingConfig()

    audio = audio_data["audio"].copy()

    sample_rate = audio_data["sample_rate"]

    validate_audio(audio)

    original_duration = len(audio) / sample_rate

    # Step 1: Resampling
    if config.target_sample_rate is not None:

        audio = resample_audio(
            audio=audio,
            original_sample_rate=sample_rate,
            target_sample_rate=config.target_sample_rate,
        )

        sample_rate = config.target_sample_rate

    # Step 2: Normalization
    if config.normalize:

        audio = normalize_audio(
            audio=audio,
            target_peak=config.target_peak,
        )

    # Step 3: Silence Trimming
    trim_start = 0
    trim_end = len(audio)

    if config.trim_silence:

        audio, trim_start, trim_end = trim_silence(
            audio=audio,
            sample_rate=sample_rate,
            top_db=config.top_db,
        )

    processed_duration = len(audio) / sample_rate

    return {
        **audio_data,
        "audio": audio,
        "sample_rate": sample_rate,
        "original_duration": original_duration,
        "duration": processed_duration,
        "trim_start": trim_start / sample_rate,
        "trim_end": trim_end / sample_rate,
        "preprocessed": True,
    }
    
    
# preprocess_audio()
    #    |
    #    v
#   validate_audio()
    #    |
    #    v
#   resample_audio()
    #    |
    #    v
#   normalize_audio()
    #    |
    #    v
#    trim_silence()
    #    |
    #    v
#   Processed Audio