"""Tests for lora-banking77/src/train.py (baseline gate and locked hyperparameters)."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
import trl.kernels.chunked_logprob as chunked_logprob

import train


def test_train_enforces_results_json_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    outputs_dir = tmp_path / "outputs"
    outputs_dir.mkdir(parents=True)
    monkeypatch.setattr(train, "OUTPUTS_DIR", outputs_dir)
    monkeypatch.setattr(sys, "argv", ["train.py", "--smoke"])

    with pytest.raises(FileNotFoundError, match="results.json"):
        train.main()


class _FakeSplit:
    """Minimal mock dataset split supporting len() and .select()."""

    def __init__(self, n: int, selected_indices: list[int] | None = None):
        self._n = n
        self.selected_indices = selected_indices

    def __len__(self) -> int:
        return self._n

    def select(self, indices):
        idx_list = list(indices)
        return _FakeSplit(len(idx_list), selected_indices=idx_list)


def _setup_mocked_train(
    tmp_path: Path,
    sample_jsonl_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    train_size: int,
    val_size: int,
) -> dict:
    """Monkeypatch train.py paths, dataset loader, HF loaders, and SFTTrainer."""
    outputs_dir = tmp_path / "outputs"
    outputs_dir.mkdir(parents=True)
    baselines = {"tfidf_logreg": {"accuracy": 0.8}, "base_qwen3_zeroshot": {"accuracy": 0.0}}
    (outputs_dir / "results.json").write_text(
        json.dumps({"baselines_val": baselines}), encoding="utf-8"
    )

    run_dir = outputs_dir / "smoke" if "--smoke" in argv else outputs_dir
    adapter_dir = run_dir / "adapter"
    checkpoints_dir = run_dir / "checkpoints"

    monkeypatch.setattr(train, "DATA_DIR", sample_jsonl_dir)
    monkeypatch.setattr(train, "OUTPUTS_DIR", outputs_dir)
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    monkeypatch.setattr(chunked_logprob, "_TRITON_AVAILABLE", chunked_logprob._TRITON_AVAILABLE)

    captured: dict = {
        "outputs_dir": outputs_dir,
        "adapter_dir": adapter_dir,
        "checkpoints_dir": checkpoints_dir,
    }

    def fake_load_dataset(*args, **kwargs):
        captured["load_dataset_args"] = args
        captured["load_dataset_kwargs"] = kwargs
        return {"train": _FakeSplit(train_size), "validation": _FakeSplit(val_size)}

    monkeypatch.setattr(train, "load_dataset", fake_load_dataset)

    fake_tok = MagicMock()
    fake_tok.eos_token = "<|eos|>"
    fake_tok.pad_token = None

    def fake_tok_from_pretrained(model_name, **kwargs):
        captured["tok_from_pretrained"] = (model_name, kwargs)
        return fake_tok

    monkeypatch.setattr(train.AutoTokenizer, "from_pretrained", fake_tok_from_pretrained)

    import transformers.training_args as training_args_mod

    monkeypatch.setattr(training_args_mod, "is_torch_bf16_gpu_available", lambda: True)

    fake_model = MagicMock()

    def fake_model_from_pretrained(model_name, **kwargs):
        captured["model_from_pretrained"] = (model_name, kwargs)
        return fake_model

    monkeypatch.setattr(train.AutoModelForCausalLM, "from_pretrained", fake_model_from_pretrained)

    trainer_instance = MagicMock()
    trainer_instance.model = MagicMock()

    def fake_sft_trainer(**kwargs):
        captured["trainer_kwargs"] = kwargs
        return trainer_instance

    monkeypatch.setattr(train, "SFTTrainer", fake_sft_trainer)

    captured["fake_tok"] = fake_tok
    captured["fake_model"] = fake_model
    captured["trainer_instance"] = trainer_instance
    return captured


@pytest.mark.parametrize(
    ("argv", "expected_epochs"),
    [
        (["train.py", "--smoke"], 1),
        (["train.py"], 3),
    ],
)
def test_train_locked_lora_and_sft_config(
    tmp_path: Path,
    sample_jsonl_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    expected_epochs: int,
):
    captured = _setup_mocked_train(
        tmp_path, sample_jsonl_dir, monkeypatch, argv, train_size=3000, val_size=500
    )
    if "--smoke" in argv:
        (captured["outputs_dir"] / "adapter").mkdir()
        (captured["outputs_dir"] / "checkpoints").mkdir()

    train.main()

    fake_tok = captured["fake_tok"]
    fake_model = captured["fake_model"]
    trainer_instance = captured["trainer_instance"]
    adapter_dir = captured["adapter_dir"]
    checkpoints_dir = captured["checkpoints_dir"]

    assert captured["load_dataset_args"] == ("json",)
    assert captured["load_dataset_kwargs"] == {
        "data_files": {
            "train": str(sample_jsonl_dir / "train.jsonl"),
            "validation": str(sample_jsonl_dir / "val.jsonl"),
        }
    }
    assert captured["tok_from_pretrained"] == (train.MODEL_NAME, {"revision": train.MODEL_REVISION})
    has_cuda = torch.cuda.is_available()
    supports_bf16 = has_cuda and torch.cuda.is_bf16_supported()
    expected_dtype = (
        torch.bfloat16 if supports_bf16 else (torch.float16 if has_cuda else torch.float32)
    )
    assert captured["model_from_pretrained"] == (
        train.MODEL_NAME,
        {
            "revision": train.MODEL_REVISION,
            "dtype": expected_dtype,
            "device_map": "auto" if has_cuda else None,
        },
    )
    assert fake_tok.pad_token == fake_tok.eos_token
    assert fake_model.config.use_cache is False

    kw = captured["trainer_kwargs"]
    assert kw["model"] is fake_model
    assert kw["processing_class"] is fake_tok

    lora_cfg = kw["peft_config"]
    assert lora_cfg.r == 16
    assert lora_cfg.lora_alpha == 32
    assert lora_cfg.lora_dropout == pytest.approx(0.05)
    assert lora_cfg.bias == "none"
    assert str(lora_cfg.task_type).endswith("CAUSAL_LM")
    assert set(lora_cfg.target_modules) == {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }

    sft_cfg = kw["args"]
    assert sft_cfg.output_dir == str(checkpoints_dir)
    assert sft_cfg.num_train_epochs == expected_epochs
    assert sft_cfg.learning_rate == pytest.approx(2e-4)
    assert (
        str(sft_cfg.lr_scheduler_type).endswith("COSINE") or sft_cfg.lr_scheduler_type == "cosine"
    )
    assert getattr(sft_cfg, "warmup_ratio", None) == pytest.approx(0.03) or getattr(
        sft_cfg, "warmup_steps", None
    ) == pytest.approx(0.03)
    assert sft_cfg.per_device_train_batch_size == 4
    assert sft_cfg.gradient_accumulation_steps == 4
    assert sft_cfg.per_device_eval_batch_size == 4
    assert sft_cfg.prediction_loss_only is True
    assert sft_cfg.max_length == 256
    assert sft_cfg.bf16 is supports_bf16
    assert sft_cfg.activation_checkpointing is True
    assert sft_cfg.activation_checkpointing_kwargs == {"use_reentrant": False}
    expected_optim = "adamw_torch_fused" if has_cuda else "adamw_torch"
    assert str(sft_cfg.optim).endswith(expected_optim) or sft_cfg.optim == expected_optim
    assert getattr(sft_cfg.eval_strategy, "value", sft_cfg.eval_strategy) == "epoch"
    assert getattr(sft_cfg.save_strategy, "value", sft_cfg.save_strategy) == "epoch"
    assert sft_cfg.load_best_model_at_end is True
    assert sft_cfg.metric_for_best_model == "eval_loss"
    assert sft_cfg.greater_is_better is False
    assert sft_cfg.save_total_limit == 2
    assert sft_cfg.logging_steps == 25
    assert sft_cfg.seed == 42
    # TrainingArguments normalizes report_to="none" to an empty list
    assert sft_cfg.report_to == []

    if "--smoke" in argv:
        assert len(kw["train_dataset"]) == 2000
        assert len(kw["eval_dataset"]) == 250
    else:
        assert len(kw["train_dataset"]) == 3000
        assert len(kw["eval_dataset"]) == 500

    assert adapter_dir.is_dir()
    trainer_instance.model.print_trainable_parameters.assert_called_once_with()
    trainer_instance.train.assert_called_once_with()
    trainer_instance.model.save_pretrained.assert_called_once_with(str(adapter_dir))
    fake_tok.save_pretrained.assert_called_once_with(str(adapter_dir))


@pytest.mark.parametrize("existing", ["adapter", "checkpoints", "final_test", "empty_baselines"])
def test_full_training_protects_existing_runs(tmp_path, sample_jsonl_dir, monkeypatch, existing):
    run = _setup_mocked_train(tmp_path, sample_jsonl_dir, monkeypatch, ["train.py"], 100, 20)
    path = run["outputs_dir"] / "results.json"
    results = json.loads(path.read_text())
    if existing == "empty_baselines":
        results["baselines_val"] = {}
    elif existing == "final_test":
        results["final_test"] = {}
    else:
        (run["outputs_dir"] / existing).mkdir()
    path.write_text(json.dumps(results))
    with pytest.raises(ValueError if existing == "empty_baselines" else FileExistsError):
        train.main()
    assert "load_dataset_args" not in run


def test_train_smoke_clamps_to_smaller_splits(
    tmp_path: Path, sample_jsonl_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    captured = _setup_mocked_train(
        tmp_path,
        sample_jsonl_dir,
        monkeypatch,
        ["train.py", "--smoke"],
        train_size=120,
        val_size=30,
    )

    train.main()

    kw = captured["trainer_kwargs"]
    assert kw["args"].num_train_epochs == 1
    assert len(kw["train_dataset"]) == 120
    assert len(kw["eval_dataset"]) == 30
    assert kw["train_dataset"].selected_indices == list(range(120))
    assert kw["eval_dataset"].selected_indices == list(range(30))


def test_configure_no_compiler_fallback_disables_triton_when_no_compiler(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("CC", raising=False)
    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    monkeypatch.setattr(train.shutil, "which", lambda cmd: None)
    monkeypatch.setattr(chunked_logprob, "_TRITON_AVAILABLE", True)

    train._configure_no_compiler_fallback()

    assert os.environ.get("USE_HUB_KERNELS") == "NO"
    assert chunked_logprob._TRITON_AVAILABLE is False


@pytest.mark.parametrize("compiler_kind", ["cc_env", "gcc", "clang"])
def test_configure_no_compiler_fallback_noop_when_compiler_present(
    monkeypatch: pytest.MonkeyPatch,
    compiler_kind: str,
):
    monkeypatch.delenv("CC", raising=False)
    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    monkeypatch.setattr(chunked_logprob, "_TRITON_AVAILABLE", True)

    if compiler_kind == "cc_env":
        monkeypatch.setenv("CC", "/usr/bin/cc")
        monkeypatch.setattr(train.shutil, "which", lambda cmd: None)
    else:
        monkeypatch.setattr(
            train.shutil,
            "which",
            lambda cmd: f"/usr/bin/{cmd}" if cmd == compiler_kind else None,
        )

    train._configure_no_compiler_fallback()

    assert "USE_HUB_KERNELS" not in os.environ
    assert chunked_logprob._TRITON_AVAILABLE is True
