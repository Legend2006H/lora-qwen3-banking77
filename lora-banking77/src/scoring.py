"""Shared exact-label metrics for the language model and linear baseline."""

from sklearn.metrics import accuracy_score, f1_score

if __package__:
    from .runtime import generate
else:
    from runtime import generate


def score(rows: list[dict], predictions: list[str], labels: list[str], split: str) -> dict:
    if not rows or len(rows) != len(predictions):
        raise ValueError("Expected one prediction for each row of a nonempty split")
    truth = [row["label"] for row in rows]
    vocabulary = set(labels)
    if set(truth) - vocabulary:
        raise ValueError("Split contains labels outside the Banking77 vocabulary")
    # Invalid generations count as misses without adding a 78th class to macro-F1.
    scored = [p if p in vocabulary else "__INVALID__" for p in predictions]
    return {
        "split": f"{split} ({len(rows)})",
        "accuracy": round(float(accuracy_score(truth, scored)), 4),
        "macro_f1": round(
            float(f1_score(truth, scored, labels=labels, average="macro", zero_division=0)), 4
        ),
        "valid_label_rate": round(sum(p in vocabulary for p in predictions) / len(rows), 4),
    }


def evaluate_model(model, tokenizer, rows, labels, *, split="test", batch_size=16):
    model.eval()
    predictions = []
    for start in range(0, len(rows), batch_size):
        prompts = [row["prompt"] for row in rows[start : start + batch_size]]
        predictions.extend(generate(model, tokenizer, prompts))
    return score(rows, predictions, labels, split), predictions
