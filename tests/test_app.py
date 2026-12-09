"""Tests for lora-banking77/src/app.py using FastAPI TestClient and mocked weights."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from fastapi.testclient import TestClient

import app as app_module


def _make_mock_inference_objects(decoded_output: str):
    class FakeInputs(dict):
        def to(self, device):
            return self

    tok = MagicMock()
    tok.eos_token = "<|eos|>"
    tok.eos_token_id = 2
    tok.pad_token = "<|eos|>"
    tok.pad_token_id = 2
    tok.apply_chat_template.return_value = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    tok.return_value = FakeInputs({"input_ids": torch.ones((1, 5), dtype=torch.long)})
    tok.decode.return_value = decoded_output

    model = MagicMock()
    model.device = torch.device("cpu")
    model.generate.return_value = torch.ones((1, 7), dtype=torch.long)
    return model, tok


def test_get_index_and_health_unloaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Point to missing paths so lifespan leaves model/adapter unloaded cleanly
    monkeypatch.setattr(app_module, "LABELS_PATH", tmp_path / "missing_labels.json")
    monkeypatch.setattr(app_module, "ADAPTER_DIR", tmp_path / "missing_adapter")

    with TestClient(app_module.app) as client:
        res_home = client.get("/")
        assert res_home.status_code == 200
        assert "Banking77" in res_home.text

        res_health = client.get("/health")
        assert res_health.status_code == 200
        body = res_health.json()
        assert body["status"] == "unavailable"
        assert body["model_loaded"] is False
        assert body["adapter_loaded"] is False
        assert body["num_labels"] == 0

        res_pred = client.post("/predict", json={"text": "where is my card"})
        assert res_pred.status_code == 503


def test_predict_loaded_valid_invalid_and_empty(
    tmp_path: Path, sample_labels: list[str], monkeypatch: pytest.MonkeyPatch
):
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps(sample_labels), encoding="utf-8")
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir(parents=True)

    fake_model, fake_tok = _make_mock_inference_objects("<think>ok</think>\ncard_arrival")

    monkeypatch.setattr(app_module, "LABELS_PATH", labels_path)
    monkeypatch.setattr(app_module, "ADAPTER_DIR", adapter_dir)
    monkeypatch.setattr(app_module.AutoTokenizer, "from_pretrained", lambda *a, **kw: fake_tok)
    monkeypatch.setattr(app_module.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: fake_model)
    monkeypatch.setattr(app_module.PeftModel, "from_pretrained", lambda base, path: fake_model)

    with TestClient(app_module.app) as client:
        res_health = client.get("/health")
        assert res_health.status_code == 200
        assert res_health.json() == {
            "status": "ok",
            "model_loaded": True,
            "adapter_loaded": True,
            "num_labels": len(sample_labels),
            "detail": None,
        }

        # Valid prediction
        res_ok = client.post("/predict", json={"text": "where is my card"})
        assert res_ok.status_code == 200
        assert res_ok.json() == {"intent": "card_arrival", "valid": True}

        # Invalid/unknown intent prediction still returns 200 with valid=False
        fake_tok.decode.return_value = "unknown_intent_name"
        res_unknown = client.post("/predict", json={"text": "something weird"})
        assert res_unknown.status_code == 200
        assert res_unknown.json() == {"intent": "unknown_intent_name", "valid": False}

        # Empty / whitespace-only query -> 422
        res_empty = client.post("/predict", json={"text": "   "})
        assert res_empty.status_code == 422

        # Missing text field -> 422
        res_missing = client.post("/predict", json={})
        assert res_missing.status_code == 422
