from dataclasses import dataclass

import numpy as np


@dataclass
class SegmentationConfig:
    """
    Configuration for audio segmentation.
    """

    frame_length: int = 2048

    hop_length: int = 512

    pad_end: bool = True


def validate_segmentation_input(
    audio: np.ndarray,
    sample_rate: int,
    config: SegmentationConfig,
) -> None:
    """
    Validate audio and segmentation configuration.
    """

    if not isinstance(audio, np.ndarray):
        raise TypeError("Audio must be a NumPy array.")

    if audio.ndim != 1:
        raise ValueError("Audio must be mono.")

    if audio.size == 0:
        raise ValueError("Audio data is empty.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains invalid values.")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    if config.frame_length <= 0:
        raise ValueError("Frame length must be positive.")

    if config.hop_length <= 0:
        raise ValueError("Hop length must be positive.")

    if config.hop_length > config.frame_length:
        raise ValueError(
            "Hop length cannot exceed frame length."
        )


def segment_audio(
    audio: np.ndarray,
    sample_rate: int,
    config: SegmentationConfig | None = None,
) -> dict:
    """
    Divide audio into overlapping frames.

    Args:
        audio: Mono audio signal.
        sample_rate: Audio sample rate.
        config: Segmentation configuration.

    Returns:
        Dictionary containing frames and timing information.
    """

    if config is None:
        config = SegmentationConfig()

    validate_segmentation_input(
        audio,
        sample_rate,
        config,
    )

    original_audio_length = len(audio)

    frame_length = config.frame_length

    hop_length = config.hop_length

    # Calculate the required number of frames.
    if original_audio_length <= frame_length:
        number_of_frames = 1

    else:
        remaining_samples = original_audio_length - frame_length

        if config.pad_end:
            number_of_frames = (
                int(np.ceil(remaining_samples / hop_length)) + 1
            )
        else:
            number_of_frames = (
                remaining_samples // hop_length + 1
            )

    # Calculate the required padded audio length.
    required_length = (
        (number_of_frames - 1) * hop_length + frame_length
    )

    # Pad audio if necessary.
    if required_length > original_audio_length:

        padding_size = required_length - original_audio_length

        padded_audio = np.pad(
            audio,
            (0, padding_size),
            mode="constant",
        )

    else:
        padded_audio = audio

    # Generate frame start positions.
    start_samples = (
        np.arange(number_of_frames) * hop_length
    )

    # Create frames using NumPy sliding windows.
    all_windows = np.lib.stride_tricks.sliding_window_view(
        padded_audio,
        window_shape=frame_length,
    )

    frames = all_windows[
        start_samples
    ].copy()

    frames = frames.astype(np.float32)

    # Calculate actual valid samples in each frame.
    valid_samples = np.clip(
        original_audio_length - start_samples,
        0,
        frame_length,
    )

    # Calculate frame timestamps.
    start_times = start_samples / sample_rate

    end_times = np.minimum(
        (start_samples + frame_length) / sample_rate,
        original_audio_length / sample_rate,
    )

    return {
        "frames": frames,
        "number_of_frames": number_of_frames,
        "frame_length": frame_length,
        "hop_length": hop_length,
        "sample_rate": sample_rate,
        "duration": original_audio_length / sample_rate,
        "start_samples": start_samples,
        "valid_samples": valid_samples,
        "start_times": start_times,
        "end_times": end_times,
    }