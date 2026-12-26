"""Tests for lora-banking77/src/prepare_data.py."""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import prepare_data
from utils import SYSTEM_PROMPT, load_jsonl


def _make_mock_tokenizer() -> MagicMock:
    tok = MagicMock()
    tok.eos_token = "<|endoftext|>"
    tok.pad_token = None

    def fake_apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    ):
        user_msg = next(m["content"] for m in messages if m["role"] == "user")
        return f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"

    tok.apply_chat_template.side_effect = fake_apply_chat_template
    return tok


def test_format_record_prompt_completion():
    tok = _make_mock_tokenizer()
    rec = prepare_data.format_record("my card is lost", "lost_or_stolen_card", tok)

    assert rec["text"] == "my card is lost"
    assert rec["label"] == "lost_or_stolen_card"
    assert rec["completion"] == "lost_or_stolen_card<|endoftext|>"
    assert "my card is lost" in rec["prompt"]

    tok.apply_chat_template.assert_called_once()
    call_kwargs = tok.apply_chat_template.call_args.kwargs
    assert call_kwargs["tokenize"] is False
    assert call_kwargs["add_generation_prompt"] is True
    assert call_kwargs["enable_thinking"] is False
    messages = tok.apply_chat_template.call_args.args[0]
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert messages[1] == {"role": "user", "content": "my card is lost"}


def test_load_raw_splits_local_csv(sample_csv_dir: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(prepare_data, "LOCAL_CSV_DIR", sample_csv_dir)
    train_texts, train_ids, test_texts, test_ids, label_names = prepare_data.load_raw_splits(
        local_csv=True
    )

    assert label_names == sorted(label_names)
    assert len(label_names) == 4
    assert len(train_texts) == 24
    assert len(train_ids) == 24
    assert len(test_texts) == 8
    assert len(test_ids) == 8
    assert all(0 <= idx < len(label_names) for idx in train_ids + test_ids)


def test_load_raw_splits_local_csv_missing_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(prepare_data, "LOCAL_CSV_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        prepare_data.load_raw_splits(local_csv=True)


def test_csv_vocabulary_matches_released_labels(tmp_path, monkeypatch):
    labels = json.loads((prepare_data.DATA_DIR / "labels.json").read_text())
    (tmp_path / "banking77-train.csv").write_text(
        "text,category\n" + "".join(f"query,{name}\n" for name in reversed(labels))
    )
    test_path = tmp_path / "banking77-test.csv"
    test_path.write_text("text,category\nquery,card_arrival\n")
    monkeypatch.setattr(prepare_data, "LOCAL_CSV_DIR", tmp_path)
    assert prepare_data.load_raw_splits(local_csv=True)[-1] == labels
    test_path.write_text("text,category\nquery,unknown_label\n")
    with pytest.raises(ValueError, match="Unknown category"):
        prepare_data.load_raw_splits(local_csv=True)


def test_parse_args_local_csv(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys, "argv", ["prepare_data.py"])
    assert prepare_data.parse_args().local_csv is False

    monkeypatch.setattr(sys, "argv", ["prepare_data.py", "--local-csv"])
    assert prepare_data.parse_args().local_csv is True


def test_main_stratified_splits_and_zero_overlap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out_data_dir = tmp_path / "data"
    monkeypatch.setattr(prepare_data, "DATA_DIR", out_data_dir)
    monkeypatch.setattr(prepare_data, "VAL_SIZE", 77)
    monkeypatch.setattr(sys, "argv", ["prepare_data.py"])

    label_names = [f"intent_{i:02d}" for i in range(77)]
    train_texts = []
    train_ids = []
    for label_id in range(77):
        for k in range(4):
            train_texts.append(f"train query {label_id}-{k}")
            train_ids.append(label_id)

    test_texts = [f"test query {label_id}" for label_id in range(77)]
    test_ids = list(range(77))

    monkeypatch.setattr(
        prepare_data,
        "load_raw_splits",
        lambda local_csv=False: (train_texts, train_ids, test_texts, test_ids, label_names),
    )
    tok = _make_mock_tokenizer()
    monkeypatch.setattr(prepare_data.AutoTokenizer, "from_pretrained", lambda *a, **kw: tok)

    prepare_data.main()

    assert tok.pad_token == tok.eos_token
    saved_labels = json.loads((out_data_dir / "labels.json").read_text(encoding="utf-8"))
    assert saved_labels == label_names
    assert len(saved_labels) == 77

    train_rows = load_jsonl(out_data_dir / "train.jsonl")
    val_rows = load_jsonl(out_data_dir / "val.jsonl")
    test_rows = load_jsonl(out_data_dir / "test.jsonl")

    assert len(train_rows) == 77 * 3
    assert len(val_rows) == 77
    assert len(test_rows) == 77

    # Stratified split should include every intent in both train and val
    assert len({r["label"] for r in val_rows}) == 77
    assert len({r["label"] for r in train_rows}) == 77

    train_text_set = {r["text"] for r in train_rows}
    val_text_set = {r["text"] for r in val_rows}
    test_text_set = {r["text"] for r in test_rows}
    assert train_text_set.isdisjoint(val_text_set)
    assert train_text_set.isdisjoint(test_text_set)
    assert val_text_set.isdisjoint(test_text_set)
