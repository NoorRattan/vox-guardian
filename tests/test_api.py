"""Exercise HTTP routes with no model training or external network calls."""
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import main


def test_health_reports_supported_languages():
    with TestClient(main.app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["supported_languages"] == [
        "English", "Hindi", "Malayalam", "Tamil", "Telugu"
    ]


def test_demo_renders_without_disclosing_a_configured_key():
    with patch.object(main, "API_KEY", "private-deployment-key"):
        with TestClient(main.app) as client:
            response = client.get("/")
    assert response.status_code == 200
    assert "private-deployment-key" not in response.text


def test_health_looks_for_the_model_beside_the_application(tmp_path, monkeypatch):
    model_dir = tmp_path / "app" / "model"
    model_dir.mkdir(parents=True)
    (model_dir / "model.json").write_text("{}", encoding="utf-8")
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.setattr(main, "__file__", str(tmp_path / "app" / "main.py"))
    with TestClient(main.app) as client:
        assert client.get("/health").json()["model_loaded"] is True


def test_batch_accepts_the_documented_api_key_header():
    with TestClient(main.app) as client:
        response = client.post(
            "/api/batch-voice-detection",
            headers={"x-api-key": main.API_KEY},
            json={"audio_samples": [{"language": "English", "audioFormat": "mp3", "audioBase64": "invalid"}]},
        )
    assert response.status_code == 200
    assert response.json()["total_samples"] == 1
    assert response.json()["results"][0]["status"] == "error"


def test_batch_accepts_bearer_authorization():
    with TestClient(main.app) as client:
        response = client.post(
            "/api/batch-voice-detection",
            headers={"Authorization": f"Bearer {main.API_KEY}"},
            json={"audio_samples": []},
        )
    assert response.status_code == 200


def test_batch_rejects_a_query_string_key():
    with TestClient(main.app) as client:
        response = client.post(
            "/api/batch-voice-detection",
            params={"x_api_key": main.API_KEY},
            json={"audio_samples": []},
        )
    assert response.status_code == 401
