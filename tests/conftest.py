"""Shared pytest fixtures and sys.path configuration for lora-banking77 tests."""

import csv
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "lora-banking77" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


SAMPLE_LABELS = [
    "card_arrival",
    "lost_or_stolen_card",
    "transfer_timing",
    "passcode_forgotten",
]


@pytest.fixture
def sample_labels() -> list[str]:
    """Return a small list of representative Banking77 intent names."""
    return list(SAMPLE_LABELS)


@pytest.fixture
def sample_jsonl_dir(tmp_path: Path, sample_labels: list[str]) -> Path:
    """Create a temporary data/ directory with labels.json and train/val/test JSONL files."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "labels.json").write_text(json.dumps(sample_labels, indent=2), encoding="utf-8")

    templates = {
        "card_arrival": [
            "I am still waiting on my card",
            "When will my new card arrive",
            "My card has not been delivered yet",
            "Can I track my card delivery",
            "How long does card shipping take",
        ],
        "lost_or_stolen_card": [
            "I lost my debit card today",
            "My card was stolen at the store",
            "Someone took my card please freeze it",
            "Cannot find my card anywhere",
            "I think my card is lost",
        ],
        "transfer_timing": [
            "How long does a bank transfer take",
            "My transfer has not arrived yet",
            "When will my wire transfer clear",
            "Transfer is still pending after two days",
            "Expected arrival time for transfer",
        ],
        "passcode_forgotten": [
            "I forgot my app passcode",
            "How do I reset my login PIN",
            "Cannot remember my passcode to sign in",
            "Locked out because I forgot my passcode",
            "Need to recover my forgotten passcode",
        ],
    }

    def make_rows(indices: list[int]) -> list[dict]:
        rows = []
        for idx in indices:
            for label in sample_labels:
                text = templates[label][idx % len(templates[label])]
                prompt = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
                completion = f"{label}<|im_end|>"
                rows.append(
                    {
                        "text": text,
                        "label": label,
                        "prompt": prompt,
                        "completion": completion,
                        "messages": [
                            {"role": "system", "content": "Classify the banking query."},
                            {"role": "user", "content": text},
                            {"role": "assistant", "content": label},
                        ],
                    }
                )
        return rows

    splits = {
        "train.jsonl": make_rows([0, 1, 2]),
        "val.jsonl": make_rows([3]),
        "test.jsonl": make_rows([4]),
    }
    for filename, rows in splits.items():
        with (data_dir / filename).open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    return data_dir


@pytest.fixture
def sample_csv_dir(tmp_path: Path, sample_labels: list[str]) -> Path:
    """Create temporary banking77-train.csv and banking77-test.csv with text,category columns."""
    csv_dir = tmp_path / "csv_data"
    csv_dir.mkdir(parents=True, exist_ok=True)

    train_rows = []
    test_rows = []
    for label in sample_labels:
        for i in range(6):
            train_rows.append({"text": f"Query {i} about {label}", "category": label})
        for i in range(2):
            test_rows.append({"text": f"Test query {i} about {label}", "category": label})

    for filename, rows in [
        ("banking77-train.csv", train_rows),
        ("banking77-test.csv", test_rows),
    ]:
        with (csv_dir / filename).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["text", "category"])
            writer.writeheader()
            writer.writerows(rows)

    return csv_dir
