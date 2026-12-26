"""
Shared constants, anchored paths, and helpers for the Banking77 LoRA pipeline.

WHY THIS MODULE EXISTS:
1. Anchors DATA_DIR and OUTPUTS_DIR to the `lora-banking77/` project root so scripts
   work identically whether invoked from the repo root or inside `lora-banking77/`.
2. Centralizes SYSTEM_PROMPT, clean_prediction(), load_jsonl(), and save_jsonl() so
   data prep, baseline, training, evaluation, and serving never drift out of sync.
"""

import json
import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = Path(os.environ.get("BANKING77_OUTPUTS") or PROJECT_ROOT / "outputs").resolve()

MODEL_NAME = "Qwen/Qwen3-0.6B"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"

# Keep the system instruction short and identical across train, eval, and serving
# so there is zero prompt mismatch between training and inference.
SYSTEM_PROMPT = (
    "Classify the banking query into exactly one of these 77 intents. "
    "Reply with only the intent name."
)


def clean_prediction(raw_text: str) -> str:
    """Strip any residual <think> blocks and whitespace/quotes from decoded output."""
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL)
    for line in text.splitlines():
        cleaned = line.strip().strip("`\"'").strip()
        if cleaned:
            return cleaned
    return ""


def load_jsonl(path: Path) -> list[dict]:
    """Load a UTF-8 JSONL file into a list of dictionaries."""
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path: Path, records: list[dict]) -> None:
    """Write a list of dictionaries to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
