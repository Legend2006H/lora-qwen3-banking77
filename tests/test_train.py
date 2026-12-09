"""Tests for lora-banking77/src/train.py (baseline gate and locked hyperparameters)."""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import train


def test_train_enforces_results_json_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    outputs_dir = tmp_path / "outputs"
    outputs_dir.mkdir(parents=True)
    monkeypatch.setattr(train, "OUTPUTS_DIR", outputs_dir)
    monkeypatch.setattr(sys, "argv", ["train.py", "--smoke"])

    with pytest.raises(FileNotFoundError, match="results.json"):
        train.main()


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
    outputs_dir = tmp_path / "outputs"
    outputs_dir.mkdir(parents=True)
    (outputs_dir / "results.json").write_text(json.dumps({"baselines_val": {}}), encoding="utf-8")

    monkeypatch.setattr(train, "DATA_DIR", sample_jsonl_dir)
    monkeypatch.setattr(train, "OUTPUTS_DIR", outputs_dir)
    monkeypatch.setattr(train, "ADAPTER_DIR", outputs_dir / "adapter")
    monkeypatch.setattr(train, "CHECKPOINTS_DIR", outputs_dir / "checkpoints")
    monkeypatch.setattr(sys, "argv", argv)

    # Minimal mock dataset supporting .select() and len()
    class FakeSplit:
        def __init__(self, n: int):
            self._n = n

        def __len__(self) -> int:
            return self._n

        def select(self, indices):
            return FakeSplit(len(list(indices)))

    monkeypatch.setattr(
        train,
        "load_dataset",
        lambda *a, **kw: {"train": FakeSplit(3000), "validation": FakeSplit(500)},
    )

    fake_tok = MagicMock()
    fake_tok.eos_token = "<|eos|>"
    fake_tok.pad_token = None
    monkeypatch.setattr(train.AutoTokenizer, "from_pretrained", lambda *a, **kw: fake_tok)

    import transformers.training_args as training_args_mod

    monkeypatch.setattr(training_args_mod, "is_torch_bf16_gpu_available", lambda: True)

    fake_model = MagicMock()
    monkeypatch.setattr(train.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: fake_model)

    captured = {}

    def fake_sft_trainer(**kwargs):
        captured["trainer_kwargs"] = kwargs
        trainer_instance = MagicMock()
        trainer_instance.model = MagicMock()
        return trainer_instance

    monkeypatch.setattr(train, "SFTTrainer", fake_sft_trainer)

    train.main()

    assert fake_tok.pad_token == fake_tok.eos_token
    assert fake_model.config.use_cache is False

    kw = captured["trainer_kwargs"]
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
    assert sft_cfg.num_train_epochs == expected_epochs
    assert sft_cfg.learning_rate == pytest.approx(2e-4)
    assert str(sft_cfg.lr_scheduler_type).endswith("COSINE") or sft_cfg.lr_scheduler_type == "cosine"
    assert (
        getattr(sft_cfg, "warmup_ratio", None) == pytest.approx(0.03)
        or getattr(sft_cfg, "warmup_steps", None) == pytest.approx(0.03)
    )
    assert sft_cfg.per_device_train_batch_size == 4
    assert sft_cfg.gradient_accumulation_steps == 4
    assert sft_cfg.max_length == 256
    assert sft_cfg.bf16 is True
    assert sft_cfg.gradient_checkpointing is True
    assert str(sft_cfg.optim).endswith("adamw_torch_fused") or sft_cfg.optim == "adamw_torch_fused"

    if "--smoke" in argv:
        assert len(kw["train_dataset"]) == 2000
        assert len(kw["eval_dataset"]) == 250
    else:
        assert len(kw["train_dataset"]) == 3000
        assert len(kw["eval_dataset"]) == 500
