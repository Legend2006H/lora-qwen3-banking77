"""Compare base Qwen and LoRA once for a fresh run, or inspect validation errors."""

import argparse
import json
from collections import Counter

from peft import PeftModel
from sklearn.metrics import classification_report

if __package__:
    from .runtime import load_base, load_tokenizer
    from .scoring import evaluate_model
    from .utils import DATA_DIR, OUTPUTS_DIR, load_jsonl, save_jsonl
else:
    from runtime import load_base, load_tokenizer
    from scoring import evaluate_model
    from utils import DATA_DIR, OUTPUTS_DIR, load_jsonl, save_jsonl

ADAPTER_DIR = OUTPUTS_DIR / "adapter"


def validate(labels: list[str]) -> dict:
    """Produce a repeatable validation report without opening the test split."""
    rows = load_jsonl(DATA_DIR / "val.jsonl")
    model = PeftModel.from_pretrained(load_base(), str(ADAPTER_DIR))
    metrics, predictions = evaluate_model(model, load_tokenizer(), rows, labels, split="val")
    truth = [row["label"] for row in rows]
    details = classification_report(
        truth, predictions, labels=labels, output_dict=True, zero_division=0
    )
    mistakes = Counter((a, b) for a, b in zip(truth, predictions, strict=True) if a != b)
    report = {
        "metrics": metrics,
        "by_intent": {name: details[name] for name in labels},
        "confusions": [
            {"expected": a, "predicted": b, "count": n} for (a, b), n in mistakes.most_common()
        ],
    }
    path = OUTPUTS_DIR / "validation.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Validation report saved to {path}")
    return metrics


def final_test() -> dict:
    path = OUTPUTS_DIR / "results.json"
    failures = OUTPUTS_DIR / "failures.json"
    predictions = OUTPUTS_DIR / "predictions.jsonl"
    results = json.loads(path.read_text(encoding="utf-8"))
    if "final_test" in results or predictions.exists() or failures.exists():
        raise FileExistsError(
            "Final evaluation already recorded. Use --validation for repeatable checks."
        )
    if not {"tfidf_logreg", "base_qwen3_zeroshot"}.issubset(results.get("baselines_val", {})):
        raise ValueError("Record both baselines before final evaluation")

    marker = OUTPUTS_DIR / "evaluation.lock"
    if marker.exists():
        raise FileExistsError("A final evaluation has already started for this run")
    if not (DATA_DIR / "test.jsonl").is_file():
        raise FileNotFoundError("Prepare the Banking77 splits before evaluating")
    labels = json.loads((DATA_DIR / "labels.json").read_text(encoding="utf-8"))
    tokenizer = load_tokenizer()
    base = load_base()
    # Reserve this run before reading the sealed split, even across concurrent invocations.
    marker.touch(exist_ok=False)
    rows = load_jsonl(DATA_DIR / "test.jsonl")
    print(f"1/2 Evaluating base Qwen on {len(rows)} rows...")
    base_metrics, base_preds = evaluate_model(base, tokenizer, rows, labels)
    # Attach LoRA only after base scoring. A second copy of Qwen would waste GPU memory.
    print("2/2 Evaluating the adapter...")
    model = PeftModel.from_pretrained(base, str(ADAPTER_DIR))
    metrics, preds = evaluate_model(model, tokenizer, rows, labels)
    records = [
        {
            "text": row["text"],
            "true_label": row["label"],
            "base_prediction": b,
            "lora_prediction": p,
        }
        for row, b, p in zip(rows, base_preds, preds, strict=True)
    ]
    save_jsonl(predictions, records)
    errors = [r for r in records if r["true_label"] != r["lora_prediction"]]
    failures.write_text(json.dumps(errors[:10], indent=2) + "\n", encoding="utf-8")
    results["final_test"] = {"base_qwen3_zeroshot": base_metrics, "lora_qwen3": metrics}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return results["final_test"]


def main(validation: bool = False) -> None:
    if not ADAPTER_DIR.is_dir():
        raise FileNotFoundError(f"Missing adapter directory at {ADAPTER_DIR}")
    if validation:
        labels = json.loads((DATA_DIR / "labels.json").read_text(encoding="utf-8"))
        metrics = validate(labels)
    else:
        metrics = final_test()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", action="store_true", help="Score LoRA on val.jsonl only")
    main(validation=parser.parse_args().validation)
