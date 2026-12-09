"""Tests for utils.clean_prediction, baseline.py, and evaluate.py (CPU-only, mocked)."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

import baseline
import evaluate
from utils import clean_prediction, load_jsonl


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("card_arrival", "card_arrival"),
        ("  `\"lost_or_stolen_card\"'`  ", "lost_or_stolen_card"),
        ("<think>let me reason about this\nstep 2</think>\ntransfer_timing\nextra", "transfer_timing"),
        ("<think>only thinking</think>   ", ""),
        ("", ""),
        ("\n\n  passcode_forgotten  \nignored second line", "passcode_forgotten"),
    ],
)
def test_clean_prediction(raw: str, expected: str):
    assert clean_prediction(raw) == expected


def test_run_tfidf_baseline_synthetic(sample_jsonl_dir: Path, sample_labels: list[str]):
    # Duplicate rows slightly so min_df=2 in TfidfVectorizer has enough term frequency
    train_rows = load_jsonl(sample_jsonl_dir / "train.jsonl") * 2
    val_rows = load_jsonl(sample_jsonl_dir / "val.jsonl")

    metrics = baseline.run_tfidf_baseline(train_rows, val_rows, sample_labels)

    assert metrics["split"] == f"val ({len(val_rows)})"
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert metrics["valid_label_rate"] == 1.0


def _make_fake_model_and_tokenizer(predictions: list[str]):
    """Build a lightweight mock tokenizer + model that yields predetermined predictions."""
    pred_iter = iter(predictions)

    class FakeInputs(dict):
        def to(self, device):
            return self

    tokenizer = MagicMock()
    tokenizer.eos_token = "<|eos|>"
    tokenizer.eos_token_id = 2
    tokenizer.pad_token = "<|eos|>"
    tokenizer.pad_token_id = 2

    def fake_call(prompts, return_tensors="pt", padding=True):
        batch_size = len(prompts)
        input_ids = torch.ones((batch_size, 4), dtype=torch.long)
        return FakeInputs({"input_ids": input_ids})

    tokenizer.side_effect = fake_call
    tokenizer.decode.side_effect = lambda token_ids, skip_special_tokens=True: next(pred_iter)

    model = MagicMock()
    model.device = torch.device("cpu")
    model.generate.side_effect = lambda **kwargs: torch.ones(
        (kwargs["input_ids"].shape[0], kwargs["input_ids"].shape[1] + 2),
        dtype=torch.long,
    )
    return model, tokenizer


def test_evaluate_model_metrics(sample_jsonl_dir: Path, sample_labels: list[str]):
    test_rows = load_jsonl(sample_jsonl_dir / "test.jsonl")
    # 2 exact matches, 1 valid wrong intent, 1 invalid generation
    fake_preds = [
        test_rows[0]["label"],
        test_rows[1]["label"],
        test_rows[0]["label"],  # wrong for row 2
        "<think>hmm</think>not_a_real_intent",
    ]
    model, tokenizer = _make_fake_model_and_tokenizer(fake_preds)

    metrics, preds = evaluate.evaluate_model(model, tokenizer, test_rows, sample_labels)

    assert preds == [
        test_rows[0]["label"],
        test_rows[1]["label"],
        test_rows[0]["label"],
        "not_a_real_intent",
    ]
    assert metrics["split"] == "test (4)"
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["valid_label_rate"] == pytest.approx(0.75)
    assert 0.0 <= metrics["macro_f1"] <= 1.0


def test_evaluate_main_requires_adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(evaluate, "ADAPTER_DIR", tmp_path / "missing_adapter")
    with pytest.raises(FileNotFoundError):
        evaluate.main()


def test_evaluate_main_writes_failures_and_results(
    tmp_path: Path, sample_jsonl_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    outputs_dir = tmp_path / "outputs"
    adapter_dir = outputs_dir / "adapter"
    adapter_dir.mkdir(parents=True)

    # Create 12 test rows so we verify failures.json caps at 10
    base_rows = load_jsonl(sample_jsonl_dir / "test.jsonl")
    test_rows = (base_rows * 3)[:12]
    test_path = sample_jsonl_dir / "test.jsonl"
    test_path.write_text("".join(json.dumps(r) + "\n" for r in test_rows), encoding="utf-8")

    # Pre-populate outputs/results.json with baselines_val to verify preservation
    (outputs_dir / "results.json").write_text(
        json.dumps({"baselines_val": {"tfidf_logreg": {"accuracy": 0.8}}}),
        encoding="utf-8",
    )

    monkeypatch.setattr(evaluate, "DATA_DIR", sample_jsonl_dir)
    monkeypatch.setattr(evaluate, "OUTPUTS_DIR", outputs_dir)
    monkeypatch.setattr(evaluate, "ADAPTER_DIR", adapter_dir)

    # 12 base predictions + 12 lora predictions (all wrong so 12 failures -> capped at 10)
    preds = ["wrong_base"] * 12 + ["wrong_lora"] * 12
    fake_model, fake_tok = _make_fake_model_and_tokenizer(preds)

    monkeypatch.setattr(evaluate.AutoTokenizer, "from_pretrained", lambda *a, **kw: fake_tok)
    monkeypatch.setattr(evaluate.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: fake_model)
    monkeypatch.setattr(evaluate.PeftModel, "from_pretrained", lambda base, path: fake_model)

    evaluate.main()

    failures = json.loads((outputs_dir / "failures.json").read_text(encoding="utf-8"))
    assert len(failures) == 10
    assert set(failures[0].keys()) == {"text", "true_label", "base_prediction", "lora_prediction"}
    assert failures[0]["base_prediction"] == "wrong_base"
    assert failures[0]["lora_prediction"] == "wrong_lora"

    results = json.loads((outputs_dir / "results.json").read_text(encoding="utf-8"))
    assert "baselines_val" in results
    assert "final_test" in results
    assert set(results["final_test"].keys()) == {"base_qwen3_zeroshot", "lora_qwen3"}
    assert results["final_test"]["lora_qwen3"]["accuracy"] == 0.0
    assert results["final_test"]["lora_qwen3"]["valid_label_rate"] == 0.0
