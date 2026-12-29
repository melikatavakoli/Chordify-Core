import logging
import os
import tempfile

from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Any

import basic_pitch
import pretty_midi

from basic_pitch.inference import Model, predict

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool


logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


ALLOWED_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
}

MAX_FILE_SIZE = 50 * 1024 * 1024

CHUNK_SIZE = 1024 * 1024

MODEL_PATH = (
    Path(basic_pitch.__file__).resolve().parent
    / "saved_models"
    / "icassp_2022"
    / "nmp.tflite"
)

model: Model | None = None

model_lock = Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    logger.info("Starting Basic Pitch service")

    if not MODEL_PATH.is_file():
        raise RuntimeError(
            f"TFLite model not found: {MODEL_PATH}"
        )

    logger.info(
        "Loading TFLite model: %s",
        MODEL_PATH,
    )

    model = Model(MODEL_PATH)

    logger.info(
        "Basic Pitch TFLite model loaded successfully"
    )

    try:
        yield

    finally:
        model = None

        logger.info(
            "Basic Pitch service stopped"
        )


app = FastAPI(
    title="Chordify Basic Pitch Service",
    description=(
        "Polyphonic music transcription "
        "using Spotify Basic Pitch and TFLite."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def validate_audio_file(
    filename: str | None,
) -> str:

    if not filename:
        raise ValueError(
            "Filename is required."
        )

    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format: {extension}"
        )

    return extension


def extract_notes(
    midi_data: Any,
) -> list[dict]:

    notes = []

    for instrument in midi_data.instruments:

        for note in instrument.notes:

            notes.append(
                {
                    "instrument_program": int(
                        instrument.program
                    ),
                    "instrument_name": str(
                        pretty_midi
                        .program_to_instrument_name(
                            instrument.program
                        )
                    ),
                    "pitch": int(note.pitch),
                    "note_name": str(
                        pretty_midi
                        .note_number_to_name(
                            note.pitch
                        )
                    ),
                    "start_time": round(
                        float(note.start),
                        4,
                    ),
                    "end_time": round(
                        float(note.end),
                        4,
                    ),
                    "duration": round(
                        float(
                            note.end - note.start
                        ),
                        4,
                    ),
                    "velocity": int(note.velocity),
                }
            )

    notes.sort(
        key=lambda item: item["start_time"]
    )

    return notes


def analyze_audio(
    audio_path: str,
) -> dict:

    if model is None:
        raise RuntimeError(
            "Basic Pitch model is not initialized."
        )

    with model_lock:

        _, midi_data, _ = predict(
            audio_path=audio_path,
            model_or_model_path=model,
            onset_threshold=0.5,
            frame_threshold=0.3,
            minimum_note_length=127.70,
            minimum_frequency=55.0,
            maximum_frequency=1760.0,
        )

    if midi_data is None:
        raise ValueError(
            "Basic Pitch could not generate MIDI data."
        )

    notes = extract_notes(midi_data)
    return {
        "notes": notes,
        "number_of_notes": len(notes),
        "duration": round(
            float(midi_data.get_end_time()),
            4,
        ),
    }


@app.get("/health")
async def health_check():

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Basic Pitch model is not ready.",
        )

    return {
        "status": "healthy",
        "service": "basic-pitch",
        "version": "1.0.0",
        "runtime": "tflite",
        "model_loaded": True,
    }


@app.post("/analyze")
async def analyze_audio_endpoint(
    file: UploadFile = File(...),
):

    temp_path: str | None = None

    try:

        if model is None:
            raise HTTPException(
                status_code=503,
                detail="Basic Pitch model is not ready.",
            )

        extension = validate_audio_file(
            file.filename
        )

        total_size = 0

        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False,
        ) as temp_file:

            temp_path = temp_file.name

            while True:

                chunk = await file.read(
                    CHUNK_SIZE
                )

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Audio file exceeds the 50 MB limit.",
                    )

                temp_file.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded audio file is empty.",
            )

        logger.info(
            "Analyzing audio: %s",
            file.filename,
        )

        result = await run_in_threadpool(
            analyze_audio,
            temp_path,
        )

        logger.info(
            "Analysis completed. Notes detected: %s",
            result["number_of_notes"],
        )

        return {
            "success": True,
            "data": result,
        }

    except HTTPException:
        raise

    except ValueError as exc:

        logger.warning(
            "Audio analysis failed: %s",
            exc,
        )

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:

        logger.exception(
            "Unexpected Basic Pitch error"
        )

        raise HTTPException(
            status_code=500,
            detail="Audio analysis failed.",
        ) from exc

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        await file.close()