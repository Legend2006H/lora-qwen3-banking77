"""
Prepare PolyAI/banking77 into Qwen3 chat-formatted JSONL splits.

WHY THIS SCRIPT EXISTS:
1. Splits the 10,003 training examples deterministically (seed=42) into 9,000 train
   and 1,003 validation examples so we never touch the 3,080 test examples during training.
2. Formats each example with Qwen3's chat template (enable_thinking=False) into separate
   `prompt` and `completion` fields so TRL's SFTTrainer computes training loss ONLY on
   the assistant's intent reply.
"""

import argparse
import csv
import json
from pathlib import Path

from datasets import load_dataset
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

try:
    from src.utils import (
        DATA_DIR,
        MODEL_NAME,
        MODEL_REVISION,
        PROJECT_ROOT,
        SYSTEM_PROMPT,
        save_jsonl,
    )
except ImportError:
    from utils import DATA_DIR, MODEL_NAME, MODEL_REVISION, PROJECT_ROOT, SYSTEM_PROMPT, save_jsonl

DATASET_NAME = "PolyAI/banking77"
LOCAL_CSV_DIR = PROJECT_ROOT.parent / "DATA"
SEED = 42
VAL_SIZE = 1003


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset source selection."""
    parser = argparse.ArgumentParser(
        description="Prepare Banking77 into Qwen3 chat-formatted JSONL splits."
    )
    parser.add_argument(
        "--local-csv",
        action="store_true",
        default=False,
        help="Load from ../../DATA/banking77-train.csv and banking77-test.csv instead of HF Hub.",
    )
    return parser.parse_args()


def format_record(text: str, label_name: str, tokenizer: AutoTokenizer) -> dict:
    """Format one query + label into Qwen3 prompt/completion fields."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    # WHY enable_thinking=False:
    # Qwen3 models default to emitting <think>...</think> reasoning tokens.
    # For single-label classification, thinking wastes tokens and breaks exact-match parsing.
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    # WHY prompt + completion instead of a single text string:
    # TRL SFTTrainer automatically masks `prompt` tokens with -100, so gradients only
    # flow from the assistant's intent name + EOS token.
    completion = f"{label_name}{tokenizer.eos_token}"
    return {
        "text": text,
        "label": label_name,
        "prompt": prompt,
        "completion": completion,
    }


def _read_csv_rows(path: Path) -> tuple[list[str], list[str]]:
    """Read text and category columns from a local Banking77 CSV file."""
    if not path.exists():
        raise FileNotFoundError(f"Local CSV file not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        texts: list[str] = []
        labels: list[str] = []
        for row in reader:
            texts.append(row["text"])
            labels.append(row["category"])
    return texts, labels


def load_raw_splits(
    local_csv: bool = False,
) -> tuple[list[str], list[int], list[str], list[int], list[str]]:
    """Load raw train and test splits from HF Hub (default) or local CSVs."""
    if local_csv:
        train_csv = LOCAL_CSV_DIR / "banking77-train.csv"
        test_csv = LOCAL_CSV_DIR / "banking77-test.csv"
        print(f"Loading local CSVs from: {LOCAL_CSV_DIR}")
        train_texts, train_label_names = _read_csv_rows(train_csv)
        test_texts, test_label_names = _read_csv_rows(test_csv)
        # Match the Hub ordering, including the capital R in Refund_not_showing_up.
        label_names = sorted(set(train_label_names), key=str.casefold)
        if set(test_label_names) - set(label_names):
            raise ValueError("Unknown category outside the training vocabulary")
        label_to_id = {name: idx for idx, name in enumerate(label_names)}
        train_label_ids = [label_to_id[name] for name in train_label_names]
        test_label_ids = [label_to_id[name] for name in test_label_names]
        return train_texts, train_label_ids, test_texts, test_label_ids, label_names

    print(f"Loading dataset: {DATASET_NAME}")
    ds = load_dataset(DATASET_NAME)
    label_names = list(ds["train"].features["label"].names)
    return (
        list(ds["train"]["text"]),
        list(ds["train"]["label"]),
        list(ds["test"]["text"]),
        list(ds["test"]["label"]),
        label_names,
    )


def main() -> None:
    args = parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    train_texts, train_label_ids, test_texts, test_label_ids, label_names = load_raw_splits(
        local_csv=args.local_csv
    )
    if len(label_names) != 77 or len(set(label_names)) != 77:
        raise ValueError("Expected 77 unique Banking77 labels")

    labels_path = DATA_DIR / "labels.json"
    if labels_path.exists():
        if json.loads(labels_path.read_text(encoding="utf-8")) != label_names:
            raise ValueError("Dataset labels differ from the published Banking77 vocabulary")
    else:
        labels_path.write_text(json.dumps(label_names, indent=2) + "\n", encoding="utf-8")

    print(f"Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    # WHY pad_token = eos_token:
    # Causal LMs need a pad token for batched training/generation; reusing eos_token
    # avoids resizing the embedding matrix.
    tokenizer.pad_token = tokenizer.eos_token

    # WHY stratify=train_label_ids:
    # Banking77 has 77 classes with uneven counts; stratification ensures every intent
    # appears proportionally in both the 9,000 train and 1,003 validation splits.
    tr_idx, val_idx = train_test_split(
        range(len(train_texts)),
        test_size=VAL_SIZE,
        stratify=train_label_ids,
        random_state=SEED,
    )

    train_records = [
        format_record(train_texts[i], label_names[train_label_ids[i]], tokenizer) for i in tr_idx
    ]
    val_records = [
        format_record(train_texts[i], label_names[train_label_ids[i]], tokenizer) for i in val_idx
    ]
    # Keep the 3,080 test examples sealed in data/test.jsonl for single final evaluation.
    test_records = [
        format_record(text, label_names[label_id], tokenizer)
        for text, label_id in zip(test_texts, test_label_ids)
    ]

    save_jsonl(DATA_DIR / "train.jsonl", train_records)
    save_jsonl(DATA_DIR / "val.jsonl", val_records)
    save_jsonl(DATA_DIR / "test.jsonl", test_records)

    print(
        f"Saved splits -> train: {len(train_records)}, "
        f"val: {len(val_records)}, test (sealed): {len(test_records)}"
    )


if __name__ == "__main__":
    main()
