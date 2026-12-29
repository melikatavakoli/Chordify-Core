from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health_check():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["service"] == "basic-pitch"


def test_analyze_rejects_unsupported_format():
    response = client.post(
        "/analyze",
        files={
            "file": (
                "audio.txt",
                b"invalid audio",
                "text/plain",
            )
        },
    )

    assert response.status_code == 422


def test_analyze_rejects_empty_file():
    response = client.post(
        "/analyze",
        files={
            "file": (
                "empty.wav",
                b"",
                "audio/wav",
            )
        },
    )

    assert response.status_code == 400


def test_analyze_success(monkeypatch):
    def mock_analyze_audio(audio_path):
        return {
            "notes": [
                {
                    "pitch": 64,
                    "note_name": "E4",
                    "start_time": 0.0,
                    "end_time": 1.0,
                    "duration": 1.0,
                    "velocity": 100,
                    "instrument_program": 0,
                    "instrument_name": "Acoustic Grand Piano",
                }
            ],
            "number_of_notes": 1,
            "duration": 1.0,
        }

    monkeypatch.setattr(
        "app.main.analyze_audio",
        mock_analyze_audio,
    )

    response = client.post(
        "/analyze",
        files={
            "file": (
                "sample.wav",
                b"fake audio data",
                "audio/wav",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["data"]["number_of_notes"] == 1
    assert data["data"]["notes"][0]["note_name"] == "E4"