"""Tests for utils.clean_prediction, baseline.py, and evaluate.py (CPU-only, mocked)."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from sklearn.metrics import f1_score

import baseline
import evaluate
import runtime
from utils import clean_prediction, load_jsonl


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("card_arrival", "card_arrival"),
        ('  `"lost_or_stolen_card"\'`  ', "lost_or_stolen_card"),
        (
            "<think>let me reason about this\nstep 2</think>\ntransfer_timing\nextra",
            "transfer_timing",
        ),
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
        json.dumps(
            {
                "baselines_val": {
                    "tfidf_logreg": {"accuracy": 0.8},
                    "base_qwen3_zeroshot": {"accuracy": 0},
                }
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(evaluate, "DATA_DIR", sample_jsonl_dir)
    monkeypatch.setattr(evaluate, "OUTPUTS_DIR", outputs_dir)
    monkeypatch.setattr(evaluate, "ADAPTER_DIR", adapter_dir)

    # 12 base predictions + 12 lora predictions (all wrong so 12 failures -> capped at 10)
    preds = ["wrong_base"] * 12 + ["wrong_lora"] * 12
    fake_model, fake_tok = _make_fake_model_and_tokenizer(preds)

    monkeypatch.setattr(runtime.AutoTokenizer, "from_pretrained", lambda *a, **kw: fake_tok)
    base_loader = MagicMock(return_value=fake_model)
    monkeypatch.setattr(runtime.AutoModelForCausalLM, "from_pretrained", base_loader)
    monkeypatch.setattr(evaluate.PeftModel, "from_pretrained", lambda base, path: fake_model)

    evaluate.main()

    assert base_loader.call_count == 1
    assert len(load_jsonl(outputs_dir / "predictions.jsonl")) == len(test_rows)
    with pytest.raises(FileExistsError, match="already recorded"):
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


def _patch_baseline_hf(monkeypatch: pytest.MonkeyPatch, fake_model, fake_tok) -> dict:
    """Monkeypatch baseline's HF loaders and capture their call arguments."""
    calls: dict = {}

    def fake_tok_from_pretrained(model_name, **kwargs):
        calls["tokenizer"] = (model_name, kwargs)
        return fake_tok

    def fake_model_from_pretrained(model_name, **kwargs):
        calls["model"] = (model_name, kwargs)
        return fake_model

    monkeypatch.setattr(runtime.AutoTokenizer, "from_pretrained", fake_tok_from_pretrained)
    monkeypatch.setattr(runtime.AutoModelForCausalLM, "from_pretrained", fake_model_from_pretrained)
    return calls


def test_run_base_qwen_zeroshot_setup_and_scoring(
    sample_jsonl_dir: Path, sample_labels: list[str], monkeypatch: pytest.MonkeyPatch
):
    val_rows = load_jsonl(sample_jsonl_dir / "val.jsonl")
    # 1 clean exact match, 1 <think>-wrapped exact match, 1 valid wrong label, 1 invalid label
    raw_preds = [
        val_rows[0]["label"],
        f'<think>internal reasoning</think>\n  `"{val_rows[1]["label"]}"`\nextra line',
        val_rows[0]["label"],
        "<think>hmm</think>invented_intent",
    ]
    fake_model, fake_tok = _make_fake_model_and_tokenizer(raw_preds)
    fake_tok.pad_token = None
    fake_tok.padding_side = "right"
    calls = _patch_baseline_hf(monkeypatch, fake_model, fake_tok)

    metrics = baseline.run_base_qwen_zeroshot(val_rows, sample_labels)

    assert calls["tokenizer"] == (baseline.MODEL_NAME, {"revision": runtime.MODEL_REVISION})
    assert calls["model"][0] == baseline.MODEL_NAME
    assert calls["model"][1]["use_kernels"] is False
    assert calls["model"][1]["revision"] == runtime.MODEL_REVISION
    assert fake_tok.pad_token == fake_tok.eos_token
    assert fake_tok.padding_side == "left"
    fake_model.eval.assert_called_once()

    gen_kwargs = fake_model.generate.call_args.kwargs
    assert gen_kwargs["do_sample"] is False
    assert gen_kwargs["max_new_tokens"] == runtime.MAX_NEW_TOKENS
    assert gen_kwargs["pad_token_id"] == fake_tok.pad_token_id
    assert gen_kwargs["eos_token_id"] == fake_tok.eos_token_id

    # Every decoded slice should contain only the generated tokens after prompt_len (4 -> +2)
    for call in fake_tok.decode.call_args_list:
        assert call.args[0].shape == (2,)
        assert call.kwargs == {"skip_special_tokens": True}

    y_true = [r["label"] for r in val_rows]
    y_pred_scored = [
        val_rows[0]["label"],
        val_rows[1]["label"],
        val_rows[0]["label"],
        "__INVALID__",
    ]
    expected_macro_f1 = round(
        float(
            f1_score(y_true, y_pred_scored, labels=sample_labels, average="macro", zero_division=0)
        ),
        4,
    )

    assert metrics["split"] == "val (4)"
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["valid_label_rate"] == pytest.approx(0.75)
    assert metrics["macro_f1"] == pytest.approx(expected_macro_f1)
    assert metrics["macro_f1"] == pytest.approx(round(5 / 12, 4))


def test_run_base_qwen_zeroshot_respects_val_limit_and_batching(
    sample_jsonl_dir: Path, sample_labels: list[str], monkeypatch: pytest.MonkeyPatch
):
    val_rows = load_jsonl(sample_jsonl_dir / "val.jsonl") * 6  # 24 rows total
    limit = 18  # > batch_size (16) so 2 batches (16 + 2), < 24 to verify slicing
    monkeypatch.setattr(baseline, "ZERO_SHOT_VAL_LIMIT", limit)

    raw_preds = [r["label"] for r in val_rows[:limit]]
    fake_model, fake_tok = _make_fake_model_and_tokenizer(raw_preds)
    _patch_baseline_hf(monkeypatch, fake_model, fake_tok)

    metrics = baseline.run_base_qwen_zeroshot(val_rows, sample_labels)

    assert metrics["split"] == "val (18)"
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["valid_label_rate"] == 1.0

    assert fake_tok.call_count == 2
    assert fake_model.generate.call_count == 2
    batch_prompts = [call.args[0] for call in fake_tok.call_args_list]
    assert [len(p) for p in batch_prompts] == [16, 2]
    assert batch_prompts[0] + batch_prompts[1] == [r["prompt"] for r in val_rows[:limit]]


def test_run_base_qwen_zeroshot_all_invalid_predictions(
    sample_jsonl_dir: Path, sample_labels: list[str], monkeypatch: pytest.MonkeyPatch
):
    val_rows = load_jsonl(sample_jsonl_dir / "val.jsonl")
    fake_model, fake_tok = _make_fake_model_and_tokenizer(
        ["<think>unclosed", "", "not_in_labels", "   "]
    )
    _patch_baseline_hf(monkeypatch, fake_model, fake_tok)

    metrics = baseline.run_base_qwen_zeroshot(val_rows, sample_labels)

    assert metrics == {
        "split": "val (4)",
        "accuracy": 0.0,
        "macro_f1": 0.0,
        "valid_label_rate": 0.0,
    }


def test_baseline_main_writes_results_json(
    tmp_path: Path, sample_jsonl_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    # Duplicate train rows so TfidfVectorizer(min_df=2) has >=2 term occurrences
    train_path = sample_jsonl_dir / "train.jsonl"
    train_rows = load_jsonl(train_path) * 2
    train_path.write_text("".join(json.dumps(r) + "\n" for r in train_rows), encoding="utf-8")
    val_rows = load_jsonl(sample_jsonl_dir / "val.jsonl")

    outputs_dir = tmp_path / "outputs"
    monkeypatch.setattr(baseline, "DATA_DIR", sample_jsonl_dir)
    monkeypatch.setattr(baseline, "OUTPUTS_DIR", outputs_dir)

    raw_preds = [
        val_rows[0]["label"],
        val_rows[1]["label"],
        val_rows[0]["label"],
        "unknown_label",
    ]
    fake_model, fake_tok = _make_fake_model_and_tokenizer(raw_preds)
    _patch_baseline_hf(monkeypatch, fake_model, fake_tok)

    baseline.main()

    results_path = outputs_dir / "results.json"
    assert results_path.is_file()
    results = json.loads(results_path.read_text(encoding="utf-8"))

    assert set(results.keys()) == {"baselines_val"}
    bv = results["baselines_val"]
    assert set(bv.keys()) == {"tfidf_logreg", "base_qwen3_zeroshot"}

    tfidf = bv["tfidf_logreg"]
    assert set(tfidf.keys()) == {"split", "accuracy", "macro_f1", "valid_label_rate"}
    assert tfidf["split"] == f"val ({len(val_rows)})"
    assert 0.0 <= tfidf["accuracy"] <= 1.0
    assert 0.0 <= tfidf["macro_f1"] <= 1.0
    assert tfidf["valid_label_rate"] == 1.0

    qwen = bv["base_qwen3_zeroshot"]
    assert set(qwen.keys()) == {"split", "accuracy", "macro_f1", "valid_label_rate"}
    assert qwen["split"] == f"val ({len(val_rows)})"
    assert qwen["accuracy"] == pytest.approx(0.5)
    assert qwen["valid_label_rate"] == pytest.approx(0.75)
    assert 0.0 <= qwen["macro_f1"] <= 1.0


def test_baseline_main_raises_if_data_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(baseline, "DATA_DIR", tmp_path / "missing_data")
    monkeypatch.setattr(baseline, "OUTPUTS_DIR", tmp_path / "outputs")
    with pytest.raises(FileNotFoundError):
        baseline.main()


def test_completed_run_is_protected_before_loading_data(tmp_path, monkeypatch):
    path = tmp_path / "results.json"
    path.write_text('{"final_test": {"original": true}}')
    for module in (baseline, evaluate):
        monkeypatch.setattr(module, "OUTPUTS_DIR", tmp_path)
        monkeypatch.setattr(module, "DATA_DIR", tmp_path / "absent")
    monkeypatch.setattr(evaluate, "ADAPTER_DIR", tmp_path)
    for invoke in (baseline.main, evaluate.main):
        with pytest.raises(FileExistsError):
            invoke()
    assert json.loads(path.read_text()) == {"final_test": {"original": True}}


def test_validation_reports_errors_without_test_file(tmp_path, sample_jsonl_dir, monkeypatch):
    (sample_jsonl_dir / "test.jsonl").unlink()
    rows = load_jsonl(sample_jsonl_dir / "val.jsonl")
    preds = [row["label"] for row in rows]
    preds[1] = "outside_labels"
    model, tok = _make_fake_model_and_tokenizer(preds)
    monkeypatch.setattr(evaluate, "DATA_DIR", sample_jsonl_dir)
    monkeypatch.setattr(evaluate, "OUTPUTS_DIR", tmp_path)
    monkeypatch.setattr(evaluate, "ADAPTER_DIR", tmp_path)
    monkeypatch.setattr(evaluate, "load_base", lambda: model)
    monkeypatch.setattr(evaluate, "load_tokenizer", lambda: tok)
    monkeypatch.setattr(evaluate.PeftModel, "from_pretrained", lambda base, path: model)
    evaluate.main(validation=True)
    report = json.loads((tmp_path / "validation.json").read_text())
    assert report["metrics"]["accuracy"] == 0.75
    assert report["by_intent"][rows[1]["label"]]["recall"] == 0
    assert report["confusions"] == [
        {"expected": rows[1]["label"], "predicted": "outside_labels", "count": 1}
    ]
    assert not (tmp_path / "results.json").exists()
