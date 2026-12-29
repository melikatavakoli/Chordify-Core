from pathlib import Path

from audio_analyzer.core.basic_pitch_client import (
    BasicPitchClient,
    NoteTranscriber,
)
from audio_analyzer.core.loader import load_audio
from audio_analyzer.core.preprocessing import (
    PreprocessingConfig,
    preprocess_audio,
)
from audio_analyzer.core.segmentation import (
    SegmentationConfig,
    segment_audio,
)
from audio_analyzer.features.extractor import (
    FeatureExtractionConfig,
    extract_audio_features,
)
from audio_analyzer.features.pitch import (
    PitchConfig,
    extract_pitch,
)
from audio_analyzer.features.spectrogram import SpectrogramConfig


def analyze_audio(
    file_path: str,
    basic_pitch_client: NoteTranscriber | None = None,
) -> dict:
    loaded_audio = load_audio(file_path)

    processed_audio = preprocess_audio(
        audio_data=loaded_audio,
        config=PreprocessingConfig(
            target_sample_rate=22050,
            normalize=True,
            trim_silence=True,
        ),
    )

    client = (
        basic_pitch_client
        if basic_pitch_client is not None
        else BasicPitchClient()
    )
    polyphonic_notes = client.transcribe_file(file_path)

    audio = processed_audio["audio"]
    sample_rate = processed_audio["sample_rate"]

    segmented_audio = segment_audio(
        audio=audio,
        sample_rate=sample_rate,
        config=SegmentationConfig(
            frame_length=2048,
            hop_length=512,
            pad_end=True,
        ),
    )

    extracted_features = extract_audio_features(
        audio=audio,
        sample_rate=sample_rate,
        config=FeatureExtractionConfig(
            spectrogram=SpectrogramConfig(
                n_fft=4096,
                hop_length=512,
                window="hann",
                center=True,
            )
        ),
    )

    pitch_result = extract_pitch(
        audio=audio,
        sample_rate=sample_rate,
        config=PitchConfig(
            fmin=82.41,
            fmax=1318.51,
            frame_length=2048,
            hop_length=512,
            voiced_probability_threshold=0.5,
            min_note_duration=0.05,
        ),
    )

    return {
        "file": Path(file_path).name,
        "original_audio": loaded_audio,
        "processed_audio": processed_audio,
        "segmented_audio": segmented_audio,
        "features": extracted_features,
        "pitch": pitch_result,
        "polyphonic_notes": [
            note.to_dict() for note in polyphonic_notes
        ],
    }