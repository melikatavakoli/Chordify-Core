from dataclasses import dataclass

import numpy as np

from audio_analyzer.features.chroma import (
    ChromaConfig,
    extract_chroma,
)

from audio_analyzer.features.spectrogram import (
    SpectrogramConfig,
    extract_spectrogram,
)


@dataclass
class FeatureExtractionConfig:
    spectrogram: SpectrogramConfig | None = None
    chroma: ChromaConfig | None = None


def extract_audio_features(
    audio: np.ndarray,
    sample_rate: int,
    config: FeatureExtractionConfig | None = None,
) -> dict:
    """
    Extract all currently supported audio features.
    """

    if config is None:
        config = FeatureExtractionConfig()

    spectrogram_config = (
        config.spectrogram or SpectrogramConfig()
    )

    chroma_config = config.chroma or ChromaConfig()

    spectrogram = extract_spectrogram(
        audio=audio,
        sample_rate=sample_rate,
        config=spectrogram_config,
    )

    chroma = extract_chroma(
        power_spectrogram=spectrogram["power"],
        sample_rate=sample_rate,
        n_fft=spectrogram["n_fft"],
        hop_length=spectrogram["hop_length"],
        config=chroma_config,
    )

    return {
        "spectrogram": spectrogram,
        "chroma": chroma,
        "sample_rate": sample_rate,
        "duration": len(audio) / sample_rate,
        "features_extracted": [
            "spectrogram",
            "chroma",
        ],
    }