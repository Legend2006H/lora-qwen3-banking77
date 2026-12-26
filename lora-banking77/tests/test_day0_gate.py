"""Environment checks, tokenizer integration and offline API contract."""

import importlib
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import app as app_module  # noqa: E402
from src.prepare_data import format_record  # noqa: E402
from src.utils import MODEL_NAME, MODEL_REVISION, SYSTEM_PROMPT, clean_prediction  # noqa: E402


@pytest.mark.parametrize(
    "module_name",
    [
        "torch",
        "transformers",
        "peft",
        "trl",
        "datasets",
        "accelerate",
        "sklearn",
        "fastapi",
        "uvicorn",
    ],
)
def test_core_package_imports(module_name: str) -> None:
    """Verify every required ML, serving, and utility package imports cleanly."""
    mod = importlib.import_module(module_name)
    assert mod is not None


@pytest.mark.parametrize(
    ("raw_output", "expected"),
    [
        ("<think>\nreasoning here\n</think>\nlost_or_stolen_card", "lost_or_stolen_card"),
        ("<think></think>\n\n  card_arrival  ", "card_arrival"),
        ("`activate_my_card`", "activate_my_card"),
        ('"transfer_fee_charged"', "transfer_fee_charged"),
        ("'pin_blocked'", "pin_blocked"),
        ("Refund_not_showing_up\nextra explanation line", "Refund_not_showing_up"),
        ("\n\n  `reverted_card_payment?`  \nignored second line", "reverted_card_payment?"),
        ("<think>only thinking</think>\n   ", ""),
        ("", ""),
    ],
)
def test_clean_prediction(raw_output: str, expected: str) -> None:
    """Verify clean_prediction strips thinking/quotes/backticks and preserves canonical labels."""
    assert clean_prediction(raw_output) == expected


@pytest.mark.integration
def test_qwen3_tokenizer_and_assistant_only_masking() -> None:
    """Verify Qwen3-0.6B chat template, pad=eos, -100 prompt masking, and no double-EOS."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    tok.pad_token = tok.eos_token
    assert tok.pad_token_id == tok.eos_token_id

    record = format_record("my card was lost", "lost_or_stolen_card", tok)
    prompt = record["prompt"]
    completion = record["completion"]

    assert "<think>" in prompt and "</think>" in prompt
    assert SYSTEM_PROMPT in prompt
    assert completion == f"lost_or_stolen_card{tok.eos_token}"

    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tok(prompt + completion, add_special_tokens=False)["input_ids"]
    n_prompt = len(prompt_ids)
    labels = [-100] * n_prompt + full_ids[n_prompt:]

    assert len(full_ids) < 256
    assert full_ids[:n_prompt] == prompt_ids
    assert all(lbl == -100 for lbl in labels[:n_prompt])
    assert len(labels[n_prompt:]) > 0
    assert all(lbl != -100 for lbl in labels[n_prompt:])
    assert full_ids[-1] == tok.eos_token_id
    assert full_ids[-2] != tok.eos_token_id


def _make_mock_predictor(decoded_output: str):
    """Create lightweight mocked tokenizer and model for FastAPI CPU tests."""
    mock_inputs = MagicMock()
    mock_inputs.to.return_value = {"input_ids": torch.tensor([[10, 11, 12]])}

    mock_tokenizer = MagicMock()
    mock_tokenizer.pad_token_id = 151643
    mock_tokenizer.eos_token_id = 151643
    mock_tokenizer.apply_chat_template.return_value = (
        "<|im_start|>user\nmy card was lost<|im_end|>\n"
    )
    mock_tokenizer.return_value = mock_inputs
    mock_tokenizer.decode.return_value = decoded_output

    mock_model = MagicMock()
    mock_model.device = torch.device("cpu")
    mock_model.generate.return_value = torch.tensor([[10, 11, 12, 99, 151643]])
    return mock_tokenizer, mock_model


def test_fastapi_predict_schema_validation(monkeypatch) -> None:
    """Verify FastAPI /predict rejects whitespace with 422 and returns {intent, valid}."""
    monkeypatch.setattr(app_module, "load_classifier", lambda: None)
    with TestClient(app_module.app) as client:
        mock_tok, mock_model = _make_mock_predictor("<think>\n</think>\nlost_or_stolen_card")
        app_module.state["tokenizer"] = mock_tok
        app_module.state["model"] = mock_model
        app_module.state["label_set"] = {
            "lost_or_stolen_card",
            "Refund_not_showing_up",
            "reverted_card_payment?",
        }

        empty_resp = client.post("/predict", json={"text": "   "})
        assert empty_resp.status_code == 422

        valid_resp = client.post("/predict", json={"text": "my card was lost"})
        assert valid_resp.status_code == 200
        assert valid_resp.json() == {"intent": "lost_or_stolen_card", "valid": True}

        mock_tok.decode.return_value = "unknown_intent"
        invalid_resp = client.post("/predict", json={"text": "something else"})
        assert invalid_resp.status_code == 200
        assert invalid_resp.json() == {"intent": "unknown_intent", "valid": False}
