import json

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fastapi.testclient import TestClient

import service.app as api


ROOT = Path(__file__).resolve().parents[1]

CASES = [
    json.loads(line)
    for line in (
        ROOT / "tests/eval_cases.jsonl"
    ).read_text(encoding="utf-8").splitlines()
    if line.strip()
]


class DummyModel:

    feature_names_ = api.FEATURES

    def predict(self, X):

        assert list(X.columns) == api.FEATURES

        return np.array(
            [100000.0] * len(X)
        )


@pytest.fixture
def client(monkeypatch):

    monkeypatch.setenv(
        "MLFLOW_TRACKING_URI",
        "http://localhost:5000"
    )

    monkeypatch.setattr(
        api.mlflow,
        "set_tracking_uri",
        lambda uri: None
    )

    monkeypatch.setattr(
        api.mlflow,
        "set_registry_uri",
        lambda uri: None
    )

    version = SimpleNamespace(
        version="4",
        run_id="test-run"
    )

    fake_client = SimpleNamespace(
        get_model_version_by_alias=lambda *args: version
    )

    monkeypatch.setattr(
        api.mlflow,
        "MlflowClient",
        lambda: fake_client
    )

    monkeypatch.setattr(
        api.mlflow.catboost,
        "load_model",
        lambda uri: DummyModel()
    )

    with TestClient(api.app) as test_client:

        yield test_client


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_version(client):

    response = client.get("/version")

    assert response.status_code == 200
    assert response.json()["model_version"] == "4"
    assert response.json()["feature_count"] == 258


@pytest.mark.parametrize(
    "case",
    CASES,
    ids=[case["case_id"] for case in CASES]
)
def test_prediction_cases(client, case):

    response = client.post(
        "/predict",
        json=case["request"]
    )

    assert response.status_code == case["expected_status"]

    assert response.headers.get("X-Request-ID")

    if response.status_code == 200:

        result = response.json()

        assert result["prediction"] == 100000.0
        assert result["unit"] == "RUB/m2"
        assert result["model_version"] == "4"

        assert result["request_id"] == (
            response.headers["X-Request-ID"]
        )


def test_invalid_model_prediction(client, monkeypatch):

    monkeypatch.setattr(
        api.app.state.model,
        "predict",
        lambda X: np.array([np.nan])
    )

    response = client.post(
        "/predict",
        json=CASES[0]["request"]
    )

    assert response.status_code == 500