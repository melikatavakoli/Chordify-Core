from audio_analyzer.core.analyzer import analyze_audio


if __name__ == "__main__":

    audio_path = "samples/01 C (1).mp3"

    result = analyze_audio(audio_path)

    print("\nAudio Analysis Completed")

    print("-" * 40)

    print(f"File: {result['file']}")

    print(
        f"Sample Rate: "
        f"{result['processed_audio']['sample_rate']}"
    )

    print(
        f"Duration: "
        f"{result['processed_audio']['duration']:.2f} seconds"
    )

    print(
        f"Number of Audio Frames: "
        f"{result['segmented_audio']['number_of_frames']}"
    )

    print(
        f"Spectrogram Shape: "
        f"{result['features']['spectrogram']['magnitude'].shape}"
    )

    print(
        f"Chroma Shape: "
        f"{result['features']['chroma']['chroma'].shape}"
    )

    print(
        f"Pitch Detected: "
        f"{result['pitch']['pitch_detected']}"
    )

    print(
        f"Number of Pitch Frames: "
        f"{result['pitch']['number_of_frames']}"
    )

    print(
        f"Number of Voiced Frames: "
        f"{result['pitch']['number_of_voiced_frames']}"
    )

    print("\nDetected Notes:")

    for event in result["pitch"]["note_events"]:

        print(
            f"{event['note']:5s} | "
            f"{event['frequency']:8.2f} Hz | "
            f"{event['start_time']:7.2f}s - "
            f"{event['end_time']:7.2f}s | "
            f"Duration: {event['duration']:.2f}s"
        )

    print("\nPolyphonic Notes (Basic Pitch):")

    for note in result["polyphonic_notes"]:
        print(
            f"{note['note_name']:5s} | "
            f"MIDI {note['pitch']:3d} | "
            f"{note['start_time']:7.2f}s - "
            f"{note['end_time']:7.2f}s | "
            f"Duration: {note['duration']:.2f}s"
        )