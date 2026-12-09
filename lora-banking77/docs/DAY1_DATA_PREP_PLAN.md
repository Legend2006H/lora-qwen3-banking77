# Day 1 Implementation Plan: Data Preparation & Chat Formatting (`src/utils.py`, `src/prepare_data.py`)

> **Purpose:** Implement and verify the shared utilities (`src/utils.py`) and deterministic data-preparation pipeline (`src/prepare_data.py`) that transform `PolyAI/banking77` (or local `../../DATA/*.csv`) into Qwen3 chat-formatted JSONL splits (`9,000` train / `1,003` val / `3,080` sealed test) with assistant-only loss masking.  
> **Rule:** Never train, tune, or inspect `data/test.jsonl` (3,080 rows) during Day 1–4. On Day 1, `test.jsonl` is formatted and sealed solely for the single-pass Day 5 evaluation (`src/evaluate.py`).

---

## 1. Prerequisites & Current Workspace State

Before running Day 1 steps, confirm Day 0 (`docs/DAY0_GATE_CHECK_PLAN.md`) is complete:
- **Virtual environment (Linux ext4):** `~/.venvs/lora-banking77` (Python `3.12.16`) with `torch`, `transformers`, `peft`, `trl`, `datasets`, `accelerate`, `scikit-learn`, `fastapi`, `uvicorn`, `pytest`, `httpx`.
- **Environment variables (avoid OneDrive `/mnt/c` I/O churn):**
  ```bash
  export HF_HOME="$HOME/.cache/huggingface"
  export TOKENIZERS_PARALLELISM=false
  ```
- **Observed codebase state in `lora-banking77/`:**
  - `src/utils.py` (50 lines) and `src/prepare_data.py` (171 lines) are implemented.
  - `data/` currently contains only `.gitkeep` (no `labels.json`, `train.jsonl`, `val.jsonl`, or `test.jsonl` generated yet).
  - Read-only local CSV mirrors exist at `DATA/banking77-train.csv` (`10,003` rows, `35–187` rows/class, `0` duplicate texts) and `DATA/banking77-test.csv` (`3,080` rows, `40` rows/class).
  - Offline CPU unit tests live in `../tests/test_prepare_data.py` and `tests/test_day0_gate.py`.

---

## 2. Detailed Design: `lora-banking77/src/utils.py`

`src/utils.py` is the single source of truth imported by all 5 pipeline scripts (`prepare_data.py`, `baseline.py`, `train.py`, `evaluate.py`, `app.py`). Centralizing these constants and helpers guarantees **zero drift** between data prep, training, evaluation, and FastAPI serving.

### 2.1 CWD-Independent Anchored Paths
```python
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # lora-banking77/
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
```
- **Why:** Using `Path(__file__).resolve().parent.parent` ensures scripts resolve `lora-banking77/data/` and `lora-banking77/outputs/` identically whether invoked from the repository root (`/mnt/c/.../LoRA`) or inside `lora-banking77/`.
- **Import compatibility:** Every `src/*.py` script uses:
  ```python
  try:
      from src.utils import ...
  except ImportError:
      from utils import ...
  ```
  so both `python lora-banking77/src/prepare_data.py` / `uvicorn src.app:app` and `pytest` (where `tests/conftest.py` puts `lora-banking77/src` on `sys.path`) resolve the exact same module.

### 2.2 Locked Model & Prompt Constants
- `MODEL_NAME = "Qwen/Qwen3-0.6B"`
- `SYSTEM_PROMPT = "Classify the banking query into exactly one of these 77 intents. Reply with only the intent name."`
  - **Why identical everywhere:** Any discrepancy between training and evaluation/serving prompts causes silent train-serve skew.

### 2.3 Output Normalization (`clean_prediction(raw_text: str) -> str`)
```python
def clean_prediction(raw_text: str) -> str:
    """Strip any residual <think> blocks and whitespace/quotes from decoded output."""
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL)
    for line in text.splitlines():
        cleaned = line.strip().strip("`\"'").strip()
        if cleaned:
            return cleaned
    return ""
```
- **Design invariants:**
  1. Removes `<think>...</think>` blocks across newlines (`re.DOTALL`) in case the base model emits reasoning despite `enable_thinking=False`.
  2. Takes only the first non-empty line and strips whitespace, backticks (`` ` ``), and quotes (`"`, `'`).
  3. **Must preserve exact casing and punctuation:** Two canonical Banking77 labels are non-lowercase-alphanumeric:
     - `Refund_not_showing_up` (uppercase `R`)
     - `reverted_card_payment?` (trailing `?`)
     Blindly calling `.lower()` or stripping `?` would turn valid predictions into false negatives.
  4. **Honesty boundary:** No fuzzy string matching or regex label repair is allowed; unparseable outputs (or an unclosed `<think>` exceeding `max_new_tokens=20`) must fail exact-match validation so `valid_label_rate` and `macro_f1` stay honest.

### 2.4 JSONL I/O (`load_jsonl`, `save_jsonl`)
- `load_jsonl(path: Path) -> list[dict]`: Reads UTF-8 line-by-line, skipping blank lines (`if line.strip()`).
- `save_jsonl(path: Path, records: list[dict]) -> None`: Creates parent directory (`path.parent.mkdir(parents=True, exist_ok=True)`) and writes one UTF-8 JSON object per line (`ensure_ascii=False`).

---

## 3. Detailed Design: `lora-banking77/src/prepare_data.py`

### 3.1 CLI & Constants
- `DATASET_NAME = "PolyAI/banking77"`
- `LOCAL_CSV_DIR = PROJECT_ROOT.parent / "DATA"` (resolves to `<repo_root>/DATA/`)
- `SEED = 42`
- `VAL_SIZE = 1003`
- `parse_args()`: Exposes `--local-csv` (`action="store_true"`, `default=False`) to switch between Hugging Face Hub and offline CSV loading.

### 3.2 Raw Dataset Loading (`load_raw_splits(local_csv: bool = False)`)
Returns `(train_texts, train_label_ids, test_texts, test_label_ids, label_names)`:
1. **Default mode (`--local-csv` omitted):**
   - Calls `load_dataset("PolyAI/banking77")`.
   - `label_names = list(ds["train"].features["label"].names)` (77 canonical intents in Hugging Face's case-insensitive alphabetical order, starting with `activate_my_card`).
   - Extracts `train` (`10,003` rows) and `test` (`3,080` rows).
2. **Offline CSV mode (`--local-csv`):**
   - Reads `DATA/banking77-train.csv` and `DATA/banking77-test.csv` via `csv.DictReader` (`text`, `category` columns). Raises `FileNotFoundError` if missing.
   - Builds `label_names = sorted(set(train_label_names) | set(test_label_names))` (Python ASCII sort, where uppercase `'R'` puts `Refund_not_showing_up` at index `0`).
   - Maps `label_to_id` to integer IDs for stratification.
3. **Important determinism note (verified on the actual dataset):**
   - Both sources contain the **exact same set of 77 intent strings** (`set(hf_labels) == set(csv_labels)`), and evaluation/serving check membership against `set(labels)` or `f1_score(..., labels=labels)` which are order-invariant.
   - However, because HF Hub sorts `Refund_not_showing_up` case-insensitively (index `51`) while Python `sorted()` sorts by ASCII (index `0`), `train_test_split(..., stratify=train_label_ids, random_state=42)` produces different stratified `9,000 / 1,003` index assignments between the two modes.
   - **Rule:** Choose **one** source on Day 1 (default HF Hub `PolyAI/banking77`, or `--local-csv` if offline) and do not switch mid-experiment after Day 2 baselines are recorded.

### 3.3 Stratified Splitting (`9,000` Train / `1,003` Val / `3,080` Sealed Test)
```python
tr_idx, val_idx = train_test_split(
    range(len(train_texts)),
    test_size=VAL_SIZE,
    stratify=train_label_ids,
    random_state=SEED,
)
```
- **Why split `10,003` into `9,000` + `1,003`:**
  - Banking77 has uneven class counts (`35` to `187` examples per intent in train).
  - `stratify=train_label_ids` guarantees all 77 classes appear proportionally in both `train.jsonl` and `val.jsonl`.
  - Keeping `val.jsonl` (`1,003` rows) separate allows honest pre-training baselines (Day 2) and epoch-level validation checkpoint selection (Day 3–4) while keeping all `3,080` rows of `test.jsonl` completely sealed until Day 5.

### 3.4 Tokenizer & Qwen3 Chat Formatting (`format_record`)
1. **Tokenizer setup:**
   ```python
   tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
   tokenizer.pad_token = tokenizer.eos_token
   ```
   - `Qwen/Qwen3-0.6B` tokenizer defaults to `pad_token = "<|endoftext|>"` (`151643`) and `eos_token = "<|im_end|>"` (`151645`) (with `vocab_size=151643`, `len(tokenizer)=151669`, and model config `vocab_size=151936`).
   - Reusing an existing special token (`eos_token` = `<|im_end|>`, ID `151645`) instead of adding a new `[PAD]` token avoids resizing the model's embedding matrix, satisfies the locked `AGENTS.md` / `SPEC.md` rule (`pad_token = eos_token`), and keeps `prepare_data.py`, `baseline.py`, `train.py`, `evaluate.py`, and `app.py` identical.
   - **Why `pad_token == eos_token` does NOT corrupt EOS loss in `trl==1.20.0`:** Verified in `trl.trainer.sft_trainer.DataCollatorForLanguageModeling.torch_call`, TRL pads pre-built `labels` directly with `padding_value=-100` (and sets `attention_mask=0` on padded positions) rather than overwriting `labels[labels == pad_token_id] = -100`. Therefore the real trailing `<|im_end|>` in `completion` retains its target ID `151645` in `labels` while right-side batch padding receives `-100`.
2. **Prompt construction (`enable_thinking=False`):**
   ```python
   messages = [
       {"role": "system", "content": SYSTEM_PROMPT},
       {"role": "user", "content": text},
   ]
   prompt = tokenizer.apply_chat_template(
       messages,
       tokenize=False,
       add_generation_prompt=True,
       enable_thinking=False,
   )
   ```
   - Exact rendered `prompt` string:
     ```text
     <|im_start|>system
     Classify the banking query into exactly one of these 77 intents. Reply with only the intent name.<|im_end|>
     <|im_start|>user
     {text}<|im_end|>
     <|im_start|>assistant
     <think>

     </think>

     ```
   - **Why `enable_thinking=False`:** Qwen3 defaults to thinking mode (`<think>...</think>`), which burns our `max_new_tokens=20` generation budget on reasoning prose and breaks exact-match single-label classification. Passing `enable_thinking=False` inserts the empty `<think>\n\n</think>\n\n` scaffold so the model emits the intent name immediately.
3. **Completion & Assistant-Only Loss Masking (`prompt` + `completion`):**
   ```python
   completion = f"{label_name}{tokenizer.eos_token}"
   ```
   - Exact rendered `completion` string: `"{label_name}<|im_end|>"` (no trailing `\n` after `<|im_end|>`).
   - **Why separate `prompt` and `completion` fields instead of a single `text` or `messages` field:**
     - Qwen3's Jinja `chat_template` lacks `{% generation %}` tags, so raw `messages` cannot rely on Jinja assistant-mask generation.
     - In `trl==1.20.0`, `SFTTrainer` detects `"prompt" in dataset_sample and "completion" in dataset_sample`, automatically enables `completion_only_loss=True`, checks `completion.endswith(eos_token)` (preventing double-EOS), computes `common_prefix_length(prompt_ids, prompt_completion_ids)`, and masks every prompt token—including `<|im_start|>system...`, user text, and `<think>\n\n</think>\n\n`—with `-100`.
     - **Empirically verified across all 77 labels & all 10,003 train rows:**
       - `0` BPE token-boundary merges across `\n\n` -> `{label_name}` (prompt tokens are an exact prefix of `prompt + completion`).
       - Max completion length across all 77 intents (including `<|im_end|>`) is `10` tokens (fits comfortably inside `max_new_tokens=20`).
       - Max full `prompt + completion` length across all 10,003 train rows is `141` tokens (fits comfortably inside `max_length=256` with zero truncation).

### 3.5 Output Artifacts & Exact Schemas (`lora-banking77/data/`)
| File | Rows | Purpose | Sealed? |
|---|---:|---|---|
| `data/labels.json` | `77` | JSON array of canonical Banking77 intent strings | No (shared vocab) |
| `data/train.jsonl` | `9,000` | Training records (`text`, `label`, `prompt`, `completion`) | No |
| `data/val.jsonl` | `1,003` | Validation records for Day 2 baselines & Day 3–4 epoch eval | No |
| `data/test.jsonl` | `3,080` | Held-out test records formatted identically to train/val | **YES — untouched until Day 5** |

Each JSONL line has 4 keys:
```json
{
  "text": "I am still waiting on my card?",
  "label": "card_arrival",
  "prompt": "<|im_start|>system\nClassify the banking query into exactly one of these 77 intents. Reply with only the intent name.<|im_end|>\n<|im_start|>user\nI am still waiting on my card?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
  "completion": "card_arrival<|im_end|>"
}
```

### 3.6 Edge Cases, Failure Modes & Downstream Contracts
1. **Error paths & guards:**
   - Missing local CSVs (`--local-csv`): `_read_csv_rows()` raises `FileNotFoundError` before creating partial splits.
   - Non-77 label count: `assert len(label_names) == 77` aborts before writing `labels.json` or JSONL splits.
   - Blank lines in JSONL: `load_jsonl()` skips blank/whitespace-only lines (`if line.strip()`); `save_jsonl()` creates parent directories automatically and overwrites atomically per run (re-running is idempotent for a fixed dataset source).
   - Unclosed `<think>` tags at inference: `re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL)` leaves unclosed `<think>...` intact, so `clean_prediction()` returns a non-canonical string and fails `intent in label_set` (`valid=False`) rather than silently guessing.
   - Upstream near-duplicates: `PolyAI/banking77` has `0` verbatim query overlaps between train (`10,003`) and test (`3,080`), and `6` queries that match only after `.strip()` (differing by leading/trailing `\n`). Per project rules, upstream texts are preserved verbatim without silent deduplication.
2. **Downstream consumers of Day 1 artifacts:**
   - `src/baseline.py`: Loads `labels.json`, `train.jsonl`, and `val.jsonl`; uses `r["text"]`/`r["label"]` for TF-IDF + LogReg and `r["prompt"]` + `clean_prediction()` for zero-shot Qwen3-0.6B (`val[:500]`).
   - `src/train.py`: Loads `train.jsonl` and `val.jsonl` via `datasets.load_dataset("json", ...)`; relies on `prompt` + `completion` triggering `completion_only_loss=True` in `SFTTrainer` (`max_length=256`).
   - `src/evaluate.py`: Unseals `test.jsonl` **once** after training; scores Base vs. LoRA against `labels.json` using `r["prompt"]` and `clean_prediction()`.
   - `src/app.py`: Loads `labels.json` in FastAPI `lifespan` and formats live user queries with the exact same `SYSTEM_PROMPT`, `enable_thinking=False`, and `clean_prediction()`.

---

## 4. Step-by-Step Day 1 Execution Runbook

### Step 1.1 — Pre-Flight CPU Unit Tests (Mocked, Zero Disk Writes)
Run the offline data-prep, utils, and Day 0 tokenizer tests from the repository root:
```bash
cd /mnt/c/Users/hrush/OneDrive/Desktop/LoRA
CUDA_VISIBLE_DEVICES="" ~/.venvs/lora-banking77/bin/pytest -v tests/test_prepare_data.py tests/test_baseline_and_eval.py -k "prepare_data or clean_prediction"
CUDA_VISIBLE_DEVICES="" ~/.venvs/lora-banking77/bin/pytest -v lora-banking77/tests/test_day0_gate.py
```
**Expected outcome:** All tests pass with zero modifications to `lora-banking77/data/`.

---

### Step 1.2 — Generate Canonical Labels & JSONL Splits
Run `prepare_data.py` with HF cache on Linux ext4:
```bash
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
cd /mnt/c/Users/hrush/OneDrive/Desktop/LoRA/lora-banking77

# Default (Hugging Face Hub PolyAI/banking77):
~/.venvs/lora-banking77/bin/python src/prepare_data.py

# Alternative (strictly offline, using ../../DATA/banking77-{train,test}.csv):
# ~/.venvs/lora-banking77/bin/python src/prepare_data.py --local-csv
```
**Expected stdout:**
```text
Saved splits -> train: 9000, val: 1003, test (sealed): 3080
```

---

### Step 1.3 — Post-Run Integrity & Leakage Gate Check
Verify exact counts, 77-label uniqueness and coverage, stratified class bounds, casing/punctuation preservation, schema keys, and zero verbatim train/val/test overlap without inspecting test query contents for tuning:
```bash
CUDA_VISIBLE_DEVICES="" ~/.venvs/lora-banking77/bin/python -c "
import json
from collections import Counter
import sys
sys.path.insert(0, '/mnt/c/Users/hrush/OneDrive/Desktop/LoRA/lora-banking77/src')
from utils import DATA_DIR, load_jsonl

labels = json.loads((DATA_DIR / 'labels.json').read_text(encoding='utf-8'))
assert len(labels) == 77 and len(set(labels)) == 77, f'Expected 77 unique labels, got {len(labels)}'
assert 'Refund_not_showing_up' in labels
assert 'reverted_card_payment?' in labels
label_set = set(labels)

train = load_jsonl(DATA_DIR / 'train.jsonl')
val = load_jsonl(DATA_DIR / 'val.jsonl')
test = load_jsonl(DATA_DIR / 'test.jsonl')

assert len(train) == 9000, f'train={len(train)}'
assert len(val) == 1003, f'val={len(val)}'
assert len(test) == 3080, f'test={len(test)}'

required_keys = {'text', 'label', 'prompt', 'completion'}
for name, rows in [('train', train), ('val', val), ('test', test)]:
    for r in rows:
        assert set(r.keys()) == required_keys, f'Bad keys in {name}: {r.keys()}'
        assert r['label'] in label_set, f'Unknown label in {name}: {r[\"label\"]}'
        assert r['completion'] == f\"{r['label']}<|im_end|>\"
        assert '<think>\n\n</think>\n\n' in r['prompt']

tr_counts = Counter(r['label'] for r in train)
va_counts = Counter(r['label'] for r in val)
te_counts = Counter(r['label'] for r in test)
assert len(tr_counts) == 77 and min(tr_counts.values()) >= 32 and max(tr_counts.values()) <= 168
assert len(va_counts) == 77 and min(va_counts.values()) >= 3 and max(va_counts.values()) <= 19
assert len(te_counts) == 77 and min(te_counts.values()) == 40 and max(te_counts.values()) == 40

tr_texts = {r['text'] for r in train}
va_texts = {r['text'] for r in val}
te_texts = {r['text'] for r in test}
assert tr_texts.isdisjoint(va_texts), 'Overlap between train and val!'
assert tr_texts.isdisjoint(te_texts), 'Overlap between train and test!'
assert va_texts.isdisjoint(te_texts), 'Overlap between val and test!'

print('Artifact integrity OK: 9000 train / 1003 val / 3080 sealed test / 77 labels / 0 verbatim overlap')
"
```

---

### Step 1.4 — Tokenization, Max-Length & Assistant-Only `-100` Masking Check
Verify on the actual generated `train.jsonl` and `val.jsonl` that `max_length=256` causes `0` truncations, completions fit inside `max_new_tokens=20`, no double-EOS occurs, `prompt` tokens form an exact prefix of `prompt + completion`, and `SFTTrainer` auto-enables `completion_only_loss=True`:
```bash
CUDA_VISIBLE_DEVICES="" ~/.venvs/lora-banking77/bin/python -c "
import sys
sys.path.insert(0, '/mnt/c/Users/hrush/OneDrive/Desktop/LoRA/lora-banking77/src')
from datasets import load_dataset
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from trl import SFTConfig, SFTTrainer
from utils import DATA_DIR, MODEL_NAME, load_jsonl

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
tok.pad_token = tok.eos_token

max_len = 0
max_comp = 0
for split in ('train.jsonl', 'val.jsonl'):
    for r in load_jsonl(DATA_DIR / split):
        p_ids = tok(r['prompt'], add_special_tokens=False)['input_ids']
        c_ids = tok(r['completion'], add_special_tokens=False)['input_ids']
        full_ids = tok(r['prompt'] + r['completion'], add_special_tokens=False)['input_ids']
        assert full_ids[:len(p_ids)] == p_ids, 'BPE boundary mismatch across prompt/completion'
        assert full_ids[-1] == tok.eos_token_id and full_ids[-2] != tok.eos_token_id, 'Double or missing EOS'
        max_len = max(max_len, len(full_ids))
        max_comp = max(max_comp, len(c_ids))

assert max_comp <= 20, f'Completion exceeds max_new_tokens=20: {max_comp}'
assert max_len < 256, f'Exceeds max_length=256: {max_len}'

ds = load_dataset('json', data_files={'train': str(DATA_DIR / 'train.jsonl')})['train'].select(range(10))
tiny_model = Qwen3ForCausalLM(Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1))
trainer = SFTTrainer(
    model=tiny_model,
    args=SFTConfig(output_dir='/tmp/sft_day1_check', max_length=256, use_cpu=True, report_to='none'),
    train_dataset=ds,
    processing_class=tok,
)
assert trainer.completion_only_loss is True
sample = trainer.train_dataset[0]
unmasked = [x for x in sample['labels'] if x != -100]
assert tok.decode(unmasked, skip_special_tokens=False) == ds[0]['completion']
print(f'Tokenization & SFTTrainer masking OK. Max comp={max_comp}, max full={max_len} (< 256)')
"
```

---

### Step 1.5 — CWD-Independence Smoke Check
Confirm `src/utils.py` anchors `PROJECT_ROOT`, `DATA_DIR`, and `OUTPUTS_DIR` identically—and `prepare_data.py --help` runs cleanly—from both the repository root and `lora-banking77/`:
```bash
cd /mnt/c/Users/hrush/OneDrive/Desktop/LoRA
~/.venvs/lora-banking77/bin/python -c "import sys; sys.path.insert(0, 'lora-banking77/src'); import utils; assert str(utils.PROJECT_ROOT).endswith('/lora-banking77'); assert (utils.DATA_DIR / 'labels.json').exists(); assert utils.OUTPUTS_DIR == utils.PROJECT_ROOT / 'outputs'"
~/.venvs/lora-banking77/bin/python lora-banking77/src/prepare_data.py --help >/dev/null

cd /mnt/c/Users/hrush/OneDrive/Desktop/LoRA/lora-banking77
~/.venvs/lora-banking77/bin/python -c "from src import utils; assert str(utils.PROJECT_ROOT).endswith('/lora-banking77'); assert (utils.DATA_DIR / 'labels.json').exists(); assert utils.OUTPUTS_DIR == utils.PROJECT_ROOT / 'outputs'"
~/.venvs/lora-banking77/bin/python src/prepare_data.py --help >/dev/null
echo 'CWD-independence check OK'
```

---

## 5. Day 1 Gate Check Summary Table

| Gate | Runs On | What It Proves | Blocking? |
|---|---|---|---|
| **G1.1 Pre-Flight CPU Tests** | CPU | `format_record()`, `--local-csv`, `clean_prediction()`, and tokenizer masking tests pass | Yes |
| **G1.2 Split Generation** | CPU | `data/labels.json`, `train.jsonl` (9,000), `val.jsonl` (1,003), `test.jsonl` (3,080) created cleanly | Yes |
| **G1.3 Schema & Leakage Check** | CPU | All 77 intents (incl. `Refund_not_showing_up` & `reverted_card_payment?`) in train, val & test; 0 verbatim train/val/test overlap | Yes |
| **G1.4 Token Length & Masking** | CPU | Zero BPE boundary mismatches, single trailing `<|im_end|>`, max length `< 256` (`~141`) | Yes |
| **G1.5 Sealed Test Discipline** | Process | `data/test.jsonl` untouched after creation until Day 5 `src/evaluate.py` | Yes |

---

## 6. Day 1 Explain-Back Questions (Answer Before Moving to Day 2)

1. **Why do we split `10,003` into `9,000 / 1,003` with `stratify=train_label_ids` instead of training on all `10,003`?**
   - Training on all `10,003` leaves no validation set for Day 2 pre-training baselines or Day 3–4 epoch checkpoint selection, which would tempt us to peek at `data/test.jsonl` (3,080) and cause test leakage. Stratification preserves class proportions across all 77 intents (`35–187` rows/class).
2. **Why do we set `enable_thinking=False` and format `prompt` + `completion` instead of a single concatenated string?**
   - `enable_thinking=False` stops Qwen3 from generating `<think>...</think>` reasoning tokens during training/inference. Separate `prompt` and `completion` columns instruct TRL `SFTTrainer` to mask all prompt tokens (including `<think>\n\n</think>\n\n`) with `-100`, computing gradients solely on the intent label + `<|im_end|>`.
3. **Why must `clean_prediction()` preserve uppercase letters and `?`, and why must `pad_token = eos_token`?**
   - Canonical labels include `Refund_not_showing_up` and `reverted_card_payment?`; altering case or punctuation breaks exact-match scoring. Setting `pad_token = eos_token` (`<|im_end|>`) reuses an existing token without resizing embeddings, matches the locked config across all scripts, and is safe in `trl==1.20.0` because `SFTTrainer` pads `labels` directly with `-100` rather than masking `pad_token_id`.
