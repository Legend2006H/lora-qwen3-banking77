"""
Run and record pre-training baselines BEFORE any LoRA fine-tuning.

WHY THIS SCRIPT EXISTS:
Good ML practice requires recording baselines before training so we know honestly
whether LoRA actually helped. We run:
1. TF-IDF + Logistic Regression (fast, strong traditional linear baseline).
2. Base Qwen3-0.6B zero-shot on 500 validation examples (greedy, max 20 new tokens).
"""

import json

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from src.utils import DATA_DIR, MODEL_NAME, OUTPUTS_DIR, clean_prediction, load_jsonl
except ImportError:
    from utils import DATA_DIR, MODEL_NAME, OUTPUTS_DIR, clean_prediction, load_jsonl

ZERO_SHOT_VAL_LIMIT = 500
MAX_NEW_TOKENS = 20


def run_tfidf_baseline(
    train_rows: list[dict], val_rows: list[dict], labels: list[str]
) -> dict:
    # WHY TF-IDF + Logistic Regression:
    # It gives us a non-LLM reference point on the exact same 9,000 -> 1,003 split.
    clf = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
            ("logreg", LogisticRegression(max_iter=1000, C=5.0, random_state=42)),
        ]
    )
    clf.fit([r["text"] for r in train_rows], [r["label"] for r in train_rows])
    preds = clf.predict([r["text"] for r in val_rows])
    y_true = [r["label"] for r in val_rows]

    return {
        "split": f"val ({len(val_rows)})",
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "macro_f1": round(
            float(f1_score(y_true, preds, labels=labels, average="macro", zero_division=0)),
            4,
        ),
        "valid_label_rate": 1.0,
    }


def run_base_qwen_zeroshot(val_rows: list[dict], labels: list[str]) -> dict:
    subset = val_rows[:ZERO_SHOT_VAL_LIMIT]
    label_set = set(labels)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    # WHY padding_side="left":
    # Decoder-only models generate from the rightmost token; left-padding keeps prompts aligned.
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    preds = []
    batch_size = 16
    with torch.no_grad():
        for i in range(0, len(subset), batch_size):
            batch = subset[i : i + batch_size]
            inputs = tokenizer(
                [r["prompt"] for r in batch],
                return_tensors="pt",
                padding=True,
            ).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]

            # WHY do_sample=False:
            # Greedy decoding makes baseline evaluation deterministic and reproducible.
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

    y_true = [r["label"] for r in subset]
    valid_count = sum(1 for p in preds if p in label_set)
    # Invalid labels are mapped to a sentinel so they count against macro-F1 without
    # creating extra classes.
    y_pred_scored = [p if p in label_set else "__INVALID__" for p in preds]

    return {
        "split": f"val ({len(subset)})",
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "macro_f1": round(
            float(
                f1_score(
                    y_true, y_pred_scored, labels=labels, average="macro", zero_division=0
                )
            ),
            4,
        ),
        "valid_label_rate": round(valid_count / len(subset), 4),
    }


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    labels = json.loads((DATA_DIR / "labels.json").read_text(encoding="utf-8"))
    train_rows = load_jsonl(DATA_DIR / "train.jsonl")
    val_rows = load_jsonl(DATA_DIR / "val.jsonl")

    print("Running Baseline 1: TF-IDF + Logistic Regression...")
    tfidf_metrics = run_tfidf_baseline(train_rows, val_rows, labels)

    print(f"Running Baseline 2: Base {MODEL_NAME} zero-shot on {ZERO_SHOT_VAL_LIMIT} val...")
    qwen_metrics = run_base_qwen_zeroshot(val_rows, labels)

    results = {
        "baselines_val": {
            "tfidf_logreg": tfidf_metrics,
            "base_qwen3_zeroshot": qwen_metrics,
        }
    }
    out_path = OUTPUTS_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved baselines to {out_path}:\n{json.dumps(results, indent=2)}")


if __name__ == "__main__":
    main()
