"""Opt-in integration checks for the published weights. No training or test split required."""

import pytest
from fastapi.testclient import TestClient

from app import app

pytestmark = pytest.mark.integration


def test_published_adapter_classifies_a_new_message():
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok", health["detail"]
        assert health["num_labels"] == 77
        response = client.post("/predict", json={"text": "I lost my debit card on the train."})
        assert response.status_code == 200
        assert response.json() == {"intent": "lost_or_stolen_card", "valid": True}
