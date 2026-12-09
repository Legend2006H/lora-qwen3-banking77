"""
Single final evaluation on the sealed 3,080-example test set.

WHY THIS SCRIPT EXISTS:
Compares frozen Base Qwen3-0.6B vs. our trained LoRA adapter (outputs/adapter/)
on data/test.jsonl using identical greedy decoding, computing:
- Exact-match Accuracy
- Macro-F1 across all 77 canonical Banking77 labels
- Valid-Label Rate (% of outputs that match one of the 77 labels)
- 10 real failure examples saved to outputs/failures.json
"""

import gc
import json

import torch
from peft import PeftModel
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from src.utils import DATA_DIR, MODEL_NAME, OUTPUTS_DIR, clean_prediction, load_jsonl
except ImportError:
    from utils import DATA_DIR, MODEL_NAME, OUTPUTS_DIR, clean_prediction, load_jsonl

ADAPTER_DIR = OUTPUTS_DIR / "adapter"
MAX_NEW_TOKENS = 20
BATCH_SIZE = 16


def evaluate_model(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    rows: list[dict],
    labels: list[str],
) -> tuple[dict, list[str]]:
    """Run greedy decoding on all test rows and compute exact-match metrics."""
    label_set = set(labels)
    preds = []

    model.eval()
    with torch.no_grad():
        for i in range(0, len(rows), BATCH_SIZE):
            batch = rows[i : i + BATCH_SIZE]
            inputs = tokenizer(
                [r["prompt"] for r in batch],
                return_tensors="pt",
                padding=True,
            ).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]

            out_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for seq in out_ids:
                decoded = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
                preds.append(clean_prediction(decoded))

    y_true = [r["label"] for r in rows]
    valid_count = sum(1 for p in preds if p in label_set)
    # Map invalid generations to "__INVALID__" so they penalize macro-F1 honestly.
    y_pred_scored = [p if p in label_set else "__INVALID__" for p in preds]

    metrics = {
        "split": f"test ({len(rows)})",
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "macro_f1": round(
            float(
                f1_score(
                    y_true, y_pred_scored, labels=labels, average="macro", zero_division=0
                )
            ),
            4,
        ),
        "valid_label_rate": round(valid_count / len(rows), 4),
    }
    return metrics, preds


def free_gpu_memory(*objs: object) -> None:
    """Explicitly release model weights before loading the next model (16GB RAM / 8GB VRAM)."""
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    if not ADAPTER_DIR.exists():
        raise FileNotFoundError(
            f"{ADAPTER_DIR} not found. Run `python src/train.py` before evaluating."
        )

    labels = json.loads((DATA_DIR / "labels.json").read_text(encoding="utf-8"))
    test_rows = load_jsonl(DATA_DIR / "test.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print(f"1/2 Evaluating Base {MODEL_NAME} on {len(test_rows)} sealed test queries...")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    base_metrics, base_preds = evaluate_model(base_model, tokenizer, test_rows, labels)
    free_gpu_memory(base_model)

    print(f"2/2 Evaluating LoRA adapter ({ADAPTER_DIR}) on {len(test_rows)} sealed test queries...")
    lora_base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    lora_model = PeftModel.from_pretrained(lora_base, str(ADAPTER_DIR))
    lora_metrics, lora_preds = evaluate_model(lora_model, tokenizer, test_rows, labels)
    free_gpu_memory(lora_model, lora_base)

    # Collect 10 real failure examples where the LoRA model got the intent wrong.
    failures = []
    for row, base_p, lora_p in zip(test_rows, base_preds, lora_preds):
        if lora_p != row["label"]:
            failures.append(
                {
                    "text": row["text"],
                    "true_label": row["label"],
                    "base_prediction": base_p,
                    "lora_prediction": lora_p,
                }
            )
            if len(failures) >= 10:
                break

    (OUTPUTS_DIR / "failures.json").write_text(
        json.dumps(failures, indent=2), encoding="utf-8"
    )

    results_path = OUTPUTS_DIR / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    results["final_test"] = {
        "base_qwen3_zeroshot": base_metrics,
        "lora_qwen3": lora_metrics,
    }
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("Saved final test metrics to outputs/results.json and 10 failures to outputs/failures.json")
    print(json.dumps(results["final_test"], indent=2))


if __name__ == "__main__":
    main()
