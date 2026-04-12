from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app


class FakeService:
    @property
    def available_models(self) -> list[str]:
        return ["lstm"]

    def health(self) -> dict:
        return {"loaded_models": ["lstm"], "model_count": 1, "device": "cpu"}

    def predict(self, text: str, model: str, max_words: int, temperature: float) -> dict:
        return {
            "model": model,
            "seed_text": text,
            "next_words": ["is", "powerful"],
            "generated_text": f"{text} is powerful",
        }


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        app.state.service = FakeService()
        response = client.get("/health")
        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "healthy"
        assert payload["model_count"] == 1


def test_predict_endpoint() -> None:
    with TestClient(app) as client:
        app.state.service = FakeService()
        response = client.post(
            "/predict",
            json={"text": "machine learning", "model": "lstm", "max_words": 2, "temperature": 1.0},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["model"] == "lstm"
        assert payload["generated_text"].startswith("machine learning")
