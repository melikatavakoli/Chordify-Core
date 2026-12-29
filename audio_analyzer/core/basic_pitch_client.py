import math
import mimetypes
import os
from pathlib import Path
from typing import Protocol

import httpx

from audio_analyzer.core.notes import NoteEvent


DEFAULT_BASIC_PITCH_URL = "http://127.0.0.1:8001"
DEFAULT_TIMEOUT_SECONDS = 300.0


class NoteTranscriber(Protocol):
    def transcribe_file(self, file_path: str | Path) -> list[NoteEvent]:
        ...


class BasicPitchClientError(RuntimeError):
    """Base error for communication with the Basic Pitch service."""


class BasicPitchConnectionError(BasicPitchClientError):
    """Raised when the Basic Pitch service cannot be reached."""


class BasicPitchTimeoutError(BasicPitchClientError):
    """Raised when the Basic Pitch service does not respond in time."""


class BasicPitchHTTPError(BasicPitchClientError):
    def __init__(self, status_code: int):
        self.status_code = status_code
        super().__init__(
            f"Basic Pitch service returned HTTP {status_code}."
        )


class BasicPitchResponseError(BasicPitchClientError):
    """Raised when the service response does not match its contract."""


class BasicPitchClient:
    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        resolved_url = base_url or os.getenv(
            "BASIC_PITCH_URL",
            DEFAULT_BASIC_PITCH_URL,
        )

        if not resolved_url.strip():
            raise ValueError("Basic Pitch service URL cannot be empty.")

        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Timeout must be a positive finite number.")

        self.base_url = resolved_url.rstrip("/")
        self.timeout = timeout

    def transcribe_file(self, file_path: str | Path) -> list[NoteEvent]:
        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")

        content_type, _ = mimetypes.guess_type(path.name)

        try:
            with path.open("rb") as audio_file:
                response = httpx.post(
                    f"{self.base_url}/analyze",
                    files={
                        "file": (
                            path.name,
                            audio_file,
                            content_type or "application/octet-stream",
                        )
                    },
                    timeout=self.timeout,
                )
        except httpx.TimeoutException as exc:
            raise BasicPitchTimeoutError(
                "Basic Pitch service request timed out."
            ) from exc
        except httpx.RequestError as exc:
            raise BasicPitchConnectionError(
                "Could not connect to the Basic Pitch service."
            ) from exc

        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise BasicPitchHTTPError(exc.response.status_code) from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise BasicPitchResponseError(
                "Basic Pitch service returned invalid JSON."
            ) from exc

        return self._parse_notes(payload)

    @staticmethod
    def _parse_notes(payload: object) -> list[NoteEvent]:
        if not isinstance(payload, dict) or payload.get("success") is not True:
            raise BasicPitchResponseError(
                "Basic Pitch response must contain success=true."
            )

        data = payload.get("data")
        if not isinstance(data, dict):
            raise BasicPitchResponseError(
                "Basic Pitch response data must be an object."
            )

        raw_notes = data.get("notes")
        if not isinstance(raw_notes, list):
            raise BasicPitchResponseError(
                "Basic Pitch response notes must be a list."
            )

        number_of_notes = data.get("number_of_notes")
        if (
            isinstance(number_of_notes, bool)
            or not isinstance(number_of_notes, int)
            or number_of_notes != len(raw_notes)
        ):
            raise BasicPitchResponseError(
                "Basic Pitch note count does not match the notes list."
            )

        duration = data.get("duration")
        if (
            isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or not math.isfinite(duration)
            or duration < 0
        ):
            raise BasicPitchResponseError(
                "Basic Pitch response duration must be a non-negative number."
            )

        notes = [
            BasicPitchClient._parse_note(raw_note, index)
            for index, raw_note in enumerate(raw_notes)
        ]
        return sorted(notes, key=lambda note: note.start_time)

    @staticmethod
    def _parse_note(raw_note: object, index: int) -> NoteEvent:
        if not isinstance(raw_note, dict):
            raise BasicPitchResponseError(
                f"Basic Pitch note at index {index} must be an object."
            )

        pitch = raw_note.get("pitch")
        note_name = raw_note.get("note_name")
        start_time = raw_note.get("start_time")
        end_time = raw_note.get("end_time")
        velocity = raw_note.get("velocity")

        if isinstance(pitch, bool) or not isinstance(pitch, int):
            raise BasicPitchResponseError(
                f"Basic Pitch note at index {index} has an invalid pitch."
            )

        if not isinstance(note_name, str):
            raise BasicPitchResponseError(
                f"Basic Pitch note at index {index} has an invalid note name."
            )

        if (
            isinstance(start_time, bool)
            or not isinstance(start_time, (int, float))
            or isinstance(end_time, bool)
            or not isinstance(end_time, (int, float))
        ):
            raise BasicPitchResponseError(
                f"Basic Pitch note at index {index} has invalid times."
            )

        if isinstance(velocity, bool) or not isinstance(velocity, int):
            raise BasicPitchResponseError(
                f"Basic Pitch note at index {index} has invalid velocity."
            )

        try:
            return NoteEvent(
                pitch=pitch,
                note_name=note_name,
                start_time=float(start_time),
                end_time=float(end_time),
                velocity=velocity,
            )
        except (TypeError, ValueError) as exc:
            raise BasicPitchResponseError(
                f"Basic Pitch note at index {index} is invalid."
            ) from exc
