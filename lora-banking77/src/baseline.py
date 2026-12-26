"""Record both validation baselines before training a new adapter."""

import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

if __package__:
    from .runtime import load_base, load_tokenizer
    from .scoring import evaluate_model, score
    from .utils import DATA_DIR, MODEL_NAME, OUTPUTS_DIR, load_jsonl
else:
    from runtime import load_base, load_tokenizer
    from scoring import evaluate_model, score
    from utils import DATA_DIR, MODEL_NAME, OUTPUTS_DIR, load_jsonl

ZERO_SHOT_VAL_LIMIT = 500


def run_tfidf_baseline(train_rows, val_rows, labels):
    clf = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
            ("logreg", LogisticRegression(max_iter=1000, C=5.0, random_state=42)),
        ]
    )
    clf.fit([r["text"] for r in train_rows], [r["label"] for r in train_rows])
    predictions = clf.predict([r["text"] for r in val_rows])
    return score(val_rows, predictions, labels, "val")


def run_base_qwen_zeroshot(val_rows, labels):
    subset = val_rows[:ZERO_SHOT_VAL_LIMIT]
    metrics, _ = evaluate_model(load_base(), load_tokenizer(), subset, labels, split="val")
    return metrics


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS_DIR / "results.json"
    if path.exists():
        raise FileExistsError(
            f"Preserving {path}. Set BANKING77_OUTPUTS to a new directory for a new run."
        )

    labels = json.loads((DATA_DIR / "labels.json").read_text(encoding="utf-8"))
    train_rows = load_jsonl(DATA_DIR / "train.jsonl")
    val_rows = load_jsonl(DATA_DIR / "val.jsonl")
    print("1/2 Fitting TF-IDF + logistic regression...")
    linear = run_tfidf_baseline(train_rows, val_rows, labels)
    print(f"2/2 Testing {MODEL_NAME} with the original prompt...")
    base = run_base_qwen_zeroshot(val_rows, labels)
    results = {"baselines_val": {"tfidf_logreg": linear, "base_qwen3_zeroshot": base}}
    with path.open("x", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
        file.write("\n")
    print(f"Saved baselines to {path}")


if __name__ == "__main__":
    main()
