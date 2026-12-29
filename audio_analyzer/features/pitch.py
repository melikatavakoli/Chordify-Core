from dataclasses import dataclass

import librosa
import numpy as np


@dataclass
class PitchConfig:
    """
    Configuration for pitch detection using pYIN.
    """

    fmin: float = 82.41
    fmax: float = 1318.51

    frame_length: int = 2048
    hop_length: int = 512

    center: bool = True

    voiced_probability_threshold: float = 0.5

    min_note_duration: float = 0.05


def validate_pitch_input(
    audio: np.ndarray,
    sample_rate: int,
) -> None:
    """
    Validate audio input before pitch detection.
    """

    if not isinstance(audio, np.ndarray):
        raise TypeError("Audio must be a NumPy array.")

    if audio.ndim != 1:
        raise ValueError("Audio must be a mono signal.")

    if audio.size == 0:
        raise ValueError("Audio cannot be empty.")

    if not np.issubdtype(audio.dtype, np.number):
        raise TypeError("Audio must contain numeric values.")

    if not np.isfinite(audio).all():
        raise ValueError("Audio contains invalid values.")

    if not isinstance(sample_rate, (int, np.integer)):
        raise TypeError("Sample rate must be an integer.")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")


def validate_pitch_config(
    config: PitchConfig,
    sample_rate: int,
) -> None:
    """
    Validate pitch detection configuration.
    """

    if not isinstance(config, PitchConfig):
        raise TypeError("Config must be a PitchConfig instance.")

    if config.fmin <= 0:
        raise ValueError("fmin must be positive.")

    if config.fmax <= config.fmin:
        raise ValueError("fmax must be greater than fmin.")

    if config.fmax >= sample_rate / 2:
        raise ValueError(
            "fmax must be lower than the Nyquist frequency."
        )

    if config.frame_length < 2:
        raise ValueError("frame_length must be at least 2.")

    if config.hop_length <= 0:
        raise ValueError("hop_length must be positive.")

    if not 0 <= config.voiced_probability_threshold <= 1:
        raise ValueError(
            "voiced_probability_threshold must be between 0 and 1."
        )

    if config.min_note_duration < 0:
        raise ValueError("min_note_duration cannot be negative.")


def frequency_to_midi(
    frequency: float,
) -> float | None:
    """
    Convert frequency in Hz to a floating-point MIDI note number.
    """

    if not np.isfinite(frequency) or frequency <= 0:
        return None

    return float(librosa.hz_to_midi(frequency))


def midi_to_note(
    midi_number: int,
) -> dict:
    """
    Convert MIDI note number to note name and octave.
    """

    if not isinstance(midi_number, (int, np.integer)):
        raise TypeError("MIDI note number must be an integer.")

    if midi_number < 0 or midi_number > 127:
        raise ValueError("MIDI note number must be between 0 and 127.")

    note_name = librosa.midi_to_note(int(midi_number))

    octave = (int(midi_number) // 12) - 1

    return {
        "note": note_name,
        "pitch_class": note_name[:-1],
        "octave": octave,
        "midi_note": int(midi_number),
    }


def build_note_events(
    times: np.ndarray,
    f0: np.ndarray,
    voiced_flag: np.ndarray,
    voiced_probs: np.ndarray,
    sample_rate: int,
    hop_length: int,
    min_note_duration: float,
) -> list[dict]:
    """
    Group consecutive frames with the same MIDI note into note events.
    """

    if len(times) == 0:
        return []

    midi_numbers = np.full(
        len(f0),
        fill_value=-1,
        dtype=np.int32,
    )

    valid_indices = np.where(
        voiced_flag & np.isfinite(f0) & (f0 > 0)
    )[0]

    if valid_indices.size:
        midi_float = librosa.hz_to_midi(f0[valid_indices])

        midi_numbers[valid_indices] = np.rint(
            midi_float
        ).astype(np.int32)

    events = []

    current_indices = []

    for index in range(len(midi_numbers)):

        current_midi = midi_numbers[index]

        if current_midi < 0:

            if current_indices:
                event = _create_note_event(
                    indices=current_indices,
                    times=times,
                    f0=f0,
                    voiced_probs=voiced_probs,
                    sample_rate=sample_rate,
                    hop_length=hop_length,
                )

                if event["duration"] >= min_note_duration:
                    events.append(event)

                current_indices = []

            continue

        if not current_indices:
            current_indices = [index]
            continue

        previous_index = current_indices[-1]

        previous_midi = midi_numbers[previous_index]

        if current_midi == previous_midi:
            current_indices.append(index)

        else:
            event = _create_note_event(
                indices=current_indices,
                times=times,
                f0=f0,
                voiced_probs=voiced_probs,
                sample_rate=sample_rate,
                hop_length=hop_length,
            )

            if event["duration"] >= min_note_duration:
                events.append(event)

            current_indices = [index]

    if current_indices:

        event = _create_note_event(
            indices=current_indices,
            times=times,
            f0=f0,
            voiced_probs=voiced_probs,
            sample_rate=sample_rate,
            hop_length=hop_length,
        )

        if event["duration"] >= min_note_duration:
            events.append(event)

    return events


def _create_note_event(
    indices: list[int],
    times: np.ndarray,
    f0: np.ndarray,
    voiced_probs: np.ndarray,
    sample_rate: int,
    hop_length: int,
) -> dict:
    """
    Create a note event from consecutive pitch frames.
    """

    first_index = indices[0]
    last_index = indices[-1]

    start_time = float(times[first_index])

    end_time = min(
        float(times[last_index] + hop_length / sample_rate),
        float(times[-1] + hop_length / sample_rate),
    )

    median_frequency = float(
        np.median(f0[indices])
    )

    midi_float = float(
        librosa.hz_to_midi(median_frequency)
    )

    nearest_midi = int(
        np.rint(midi_float)
    )

    note_information = midi_to_note(nearest_midi)

    cents_deviation = float(
        (midi_float - nearest_midi) * 100
    )

    return {
        **note_information,
        "frequency": median_frequency,
        "start_time": start_time,
        "end_time": end_time,
        "duration": max(0.0, end_time - start_time),
        "confidence": float(
            np.mean(voiced_probs[indices])
        ),
        "cents_deviation": cents_deviation,
    }


def extract_pitch(
    audio: np.ndarray,
    sample_rate: int,
    config: PitchConfig | None = None,
) -> dict:
    """
    Extract fundamental frequency and musical notes using pYIN.

    Returns frame-level pitch information and grouped note events.
    """

    if config is None:
        config = PitchConfig()

    validate_pitch_input(
        audio=audio,
        sample_rate=sample_rate,
    )

    validate_pitch_config(
        config=config,
        sample_rate=sample_rate,
    )

    audio = np.asarray(
        audio,
        dtype=np.float32,
    )

    f0, voiced_flag, voiced_probs = librosa.pyin(
        y=audio,
        fmin=config.fmin,
        fmax=config.fmax,
        sr=sample_rate,
        frame_length=config.frame_length,
        hop_length=config.hop_length,
        center=config.center,
        fill_na=np.nan,
    )

    times = librosa.frames_to_time(
        np.arange(len(f0)),
        sr=sample_rate,
        hop_length=config.hop_length,
    )

    f0 = np.asarray(f0, dtype=np.float32)

    voiced_flag = np.asarray(
        voiced_flag,
        dtype=bool,
    )

    voiced_probs = np.asarray(
        voiced_probs,
        dtype=np.float32,
    )

    valid_pitch = (
        voiced_flag
        & np.isfinite(f0)
        & (f0 > 0)
        & (
            voiced_probs
            >= config.voiced_probability_threshold
        )
    )

    filtered_f0 = np.where(
        valid_pitch,
        f0,
        np.nan,
    ).astype(np.float32)

    midi_numbers = np.full(
        len(f0),
        fill_value=-1,
        dtype=np.int32,
    )

    midi_float = np.full(
        len(f0),
        fill_value=np.nan,
        dtype=np.float32,
    )

    midi_float[valid_pitch] = librosa.hz_to_midi(
        filtered_f0[valid_pitch]
    )

    midi_numbers[valid_pitch] = np.rint(
        midi_float[valid_pitch]
    ).astype(np.int32)

    note_names = []

    for midi_number in midi_numbers:

        if midi_number < 0:
            note_names.append(None)
        else:
            note_names.append(
                librosa.midi_to_note(int(midi_number))
            )

    cents_deviation = np.full(
        len(f0),
        fill_value=np.nan,
        dtype=np.float32,
    )

    cents_deviation[valid_pitch] = (
        midi_float[valid_pitch]
        - midi_numbers[valid_pitch]
    ) * 100

    events = build_note_events(
        times=times,
        f0=filtered_f0,
        voiced_flag=valid_pitch,
        voiced_probs=voiced_probs,
        sample_rate=sample_rate,
        hop_length=config.hop_length,
        min_note_duration=config.min_note_duration,
    )

    return {
        "f0": filtered_f0,
        "raw_f0": f0,
        "times": times.astype(np.float32),
        "voiced_flag": valid_pitch,
        "raw_voiced_flag": voiced_flag,
        "voiced_probs": voiced_probs,
        "midi_numbers": midi_numbers,
        "note_names": note_names,
        "cents_deviation": cents_deviation,
        "note_events": events,
        "sample_rate": sample_rate,
        "frame_length": config.frame_length,
        "hop_length": config.hop_length,
        "number_of_frames": len(f0),
        "number_of_voiced_frames": int(
            np.sum(valid_pitch)
        ),
        "pitch_detected": bool(np.any(valid_pitch)),
    }