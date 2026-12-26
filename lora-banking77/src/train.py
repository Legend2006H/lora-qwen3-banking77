"""
Fine-tune Qwen3-0.6B with LoRA using TRL SFTTrainer.

WHY THIS SCRIPT EXISTS:
Adapts frozen Qwen3-0.6B weights using a small LoRA adapter (~10M trainable params)
so the model outputs exact Banking77 intent names while fitting inside 8GB VRAM.
Use `--smoke` first (2,000 examples, 1 epoch) before running full 3-epoch training.
"""

import argparse
import json
import os
import shutil

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

try:
    from src.utils import DATA_DIR, MODEL_NAME, MODEL_REVISION, OUTPUTS_DIR
except ImportError:
    from utils import DATA_DIR, MODEL_NAME, MODEL_REVISION, OUTPUTS_DIR


def _configure_no_compiler_fallback() -> None:
    """Fall back to PyTorch ops when no C compiler is available for Triton JIT."""
    if os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang"):
        return

    # WHY: Both transformers Hub kernels (liger-kernels) and TRL's chunked log-prob
    # kernel compile Triton extensions via gcc/clang; without a C compiler, disable
    # them so transformers runs native PyTorch layers and TRL uses _forward_tile/_backward_tile.
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    try:
        import trl.kernels.chunked_logprob as chunked_logprob

        if hasattr(chunked_logprob, "_TRITON_AVAILABLE"):
            chunked_logprob._TRITON_AVAILABLE = False
    except ImportError:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for Qwen3-0.6B on Banking77")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a quick 1-epoch smoke test on 2,000 training examples.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Integrity gate: baselines should be recorded before training begins.
    results_path = OUTPUTS_DIR / "results.json"
    if not results_path.is_file():
        raise FileNotFoundError(
            "outputs/results.json not found. Run `python src/baseline.py` first "
            "so pre-training baselines are recorded before training."
        )

    results = json.loads(results_path.read_text(encoding="utf-8"))
    baselines = results.get("baselines_val", {})
    for name in ("tfidf_logreg", "base_qwen3_zeroshot"):
        if "accuracy" not in baselines.get(name, {}):
            raise ValueError(f"Missing {name} baseline in {results_path}")

    # Smoke runs must never rotate full checkpoints or replace the serving adapter.
    run_dir = OUTPUTS_DIR / "smoke" if args.smoke else OUTPUTS_DIR
    adapter_dir = run_dir / "adapter"
    checkpoints_dir = run_dir / "checkpoints"
    if not args.smoke and (
        "final_test" in results or adapter_dir.exists() or checkpoints_dir.exists()
    ):
        raise FileExistsError(
            "This run already has training artifacts or final results. "
            "Set BANKING77_OUTPUTS to a new directory and run the baselines there."
        )

    _configure_no_compiler_fallback()

    dataset = load_dataset(
        "json",
        data_files={
            "train": str(DATA_DIR / "train.jsonl"),
            "validation": str(DATA_DIR / "val.jsonl"),
        },
    )

    train_ds = dataset["train"]
    val_ds = dataset["validation"]
    if args.smoke:
        # WHY --smoke:
        # Lets us verify memory, loss curve, and adapter saving in ~1-2 minutes
        # before committing to a full 3-epoch run.
        train_ds = train_ds.select(range(min(2000, len(train_ds))))
        val_ds = val_ds.select(range(min(250, len(val_ds))))
        epochs = 1
        print(f"Running SMOKE mode: {len(train_ds)} train / {len(val_ds)} val, 1 epoch.")
    else:
        epochs = 3
        print(f"Running FULL mode: {len(train_ds)} train / {len(val_ds)} val, 3 epochs.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    # WHY pad_token = eos_token:
    # Matches prepare_data.py and enables batch padding without altering vocab size.
    tokenizer.pad_token = tokenizer.eos_token

    has_cuda = torch.cuda.is_available()
    supports_bf16 = has_cuda and torch.cuda.is_bf16_supported()
    model_dtype = (
        torch.bfloat16 if supports_bf16 else (torch.float16 if has_cuda else torch.float32)
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        dtype=model_dtype,
        device_map="auto" if has_cuda else None,
    )
    # WHY use_cache = False:
    # KV-cache is incompatible with gradient checkpointing during training.
    model.config.use_cache = False

    # Locked LoRA configuration: r=16, alpha=32, dropout=0.05 across all 7 linear layers.
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    # Locked training hyperparameters tuned for RTX 5060 (8GB VRAM).
    training_args = SFTConfig(
        output_dir=str(checkpoints_dir),
        num_train_epochs=epochs,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # Values below one are a fraction of total optimizer steps.
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,  # Effective batch size = 16
        per_device_eval_batch_size=4,
        prediction_loss_only=True,  # Saves VRAM/RAM by not storing full eval logits
        max_length=256,
        bf16=supports_bf16,
        fp16=has_cuda and not supports_bf16,
        use_cpu=not has_cuda,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch_fused" if has_cuda else "adamw_torch",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        logging_steps=25,
        seed=42,
        report_to="none",
    )

    # Because train.jsonl/val.jsonl provide `prompt` and `completion` columns,
    # SFTTrainer automatically masks `prompt` tokens with -100 (assistant-only loss).
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    trainer.model.print_trainable_parameters()
    trainer.train()

    adapter_dir.mkdir(parents=True, exist_ok=args.smoke)
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    )
    print(f"Saved LoRA adapter to {adapter_dir}. Peak VRAM: {peak_vram_gb:.2f} GB")


if __name__ == "__main__":
    main()
