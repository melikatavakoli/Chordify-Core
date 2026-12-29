from dataclasses import dataclass
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class NoteEvent:
    pitch: int
    note_name: str
    start_time: float
    end_time: float
    velocity: int

    def __post_init__(self) -> None:
        if isinstance(self.pitch, bool) or not isinstance(self.pitch, int):
            raise TypeError("Pitch must be an integer MIDI note number.")

        if not 0 <= self.pitch <= 127:
            raise ValueError("Pitch must be between 0 and 127.")

        if not isinstance(self.note_name, str) or not self.note_name.strip():
            raise ValueError("Note name must be a non-empty string.")

        if not math.isfinite(self.start_time) or not math.isfinite(self.end_time):
            raise ValueError("Note times must be finite.")

        if self.start_time < 0 or self.end_time < self.start_time:
            raise ValueError("Note times must satisfy 0 <= start_time <= end_time.")

        if isinstance(self.velocity, bool) or not isinstance(self.velocity, int):
            raise TypeError("Velocity must be an integer.")

        if not 0 <= self.velocity <= 127:
            raise ValueError("Velocity must be between 0 and 127.")

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    def to_dict(self) -> dict:
        return {
            "pitch": self.pitch,
            "note_name": self.note_name,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration": self.duration,
            "velocity": self.velocity,
        }
