# Day 2 Implementation Plan: Pre-Training Baselines (`src/baseline.py`)

> **Purpose:** Run and record honest pre-training baselines on the validation split (`data/val.jsonl`) **before** any LoRA fine-tuning begins: (1) TF-IDF + Logistic Regression on `9,000` train / `1,003` val, and (2) frozen `Qwen/Qwen3-0.6B` zero-shot on `500` val examples, saving both to `outputs/results.json`.  
> **Rule:** Never train, tune, or evaluate on `data/test.jsonl` (3,080 rows) on Day 2, and never run `src/train.py` before `outputs/results.json` exists (`src/train.py` enforces this gate).

---

## 1. Prerequisites & Current Workspace State

Before running Day 2 steps, confirm Day 0 (`docs/DAY0_GATE_CHECK_PLAN.md`) and Day 1 (`docs/DAY1_DATA_PREP_PLAN.md`) are complete:
- **Virtual environment (Linux ext4):** `~/.venvs/lora-banking77` (Python `3.12.16`) with `torch`, `transformers`, `peft`, `trl`, `datasets`, `accelerate`, `scikit-learn`, `fastapi`, `uvicorn`, `pytest`, `httpx`.
- **Environment variables (avoid OneDrive `/mnt/c` I/O churn):**
  ```bash
  export HF_HOME="$HOME/.cache/huggingface"
  export TOKENIZERS_PARALLELISM=false
  ```
- **Observed workspace state in `lora-banking77/`:**
  - `src/utils.py` (50 lines) and `src/baseline.py` (142 lines) are implemented.
  - Day 1 artifacts are generated in `data/`:
    - `data/labels.json` (`77` canonical intents)
    - `data/train.jsonl` (`9,000` rows)
    - `data/val.jsonl` (`1,003` rows)
    - `data/test.jsonl` (`3,080` rows — **sealed**, untouched on Day 2)
  - `outputs/` currently contains only `.gitkeep` (no `results.json` yet).
  - Offline CPU unit tests for `clean_prediction()` and `run_tfidf_baseline()` live in `../tests/test_baseline_and_eval.py`.

---

## 2. Detailed Design: `lora-banking77/src/baseline.py`

### 2.1 Imports, Constants & Anchored Paths
`src/baseline.py` imports shared symbols from `src/utils.py` using the CWD-independent import fallback:
```python
try:
    from src.utils import DATA_DIR, MODEL_NAME, OUTPUTS_DIR, clean_prediction, load_jsonl
except ImportError:
    from utils import DATA_DIR, MODEL_NAME, OUTPUTS_DIR, clean_prediction, load_jsonl
```
Module constants:
- `ZERO_SHOT_VAL_LIMIT = 500`
- `MAX_NEW_TOKENS = 20`

### 2.2 Baseline 1: TF-IDF + Logistic Regression (`run_tfidf_baseline`)
`run_tfidf_baseline(train_rows: list[dict], val_rows: list[dict], labels: list[str]) -> dict`:
- Builds a `sklearn.pipeline.Pipeline`:
  ```python
  clf = Pipeline(
      [
          ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
          ("logreg", LogisticRegression(max_iter=1000, C=5.0, random_state=42)),
      ]
  )
  ```
- Fits on `[r["text"] for r in train_rows]` (`9,000` raw queries) and `[r["label"] for r in train_rows]`.
- Predicts on `[r["text"] for r in val_rows]` (`1,003` raw queries).
- Returns:
  - `"split"`: `f"val ({len(val_rows)})"` (`"val (1003)"`)
  - `"accuracy"`: `round(float(accuracy_score(y_true, preds)), 4)`
  - `"macro_f1"`: `round(float(f1_score(y_true, preds, labels=labels, average="macro", zero_division=0)), 4)`
  - `"valid_label_rate"`: `1.0` (a discriminative classifier over the 77 training labels always emits a canonical label).
- **Why this baseline matters:** Provides a fast, strong non-LLM reference point on the exact same `9,000 -> 1,003` split.

### 2.3 Baseline 2: Frozen `Qwen/Qwen3-0.6B` Zero-Shot (`run_base_qwen_zeroshot`)
`run_base_qwen_zeroshot(val_rows: list[dict], labels: list[str]) -> dict`:
1. **Validation subset:** Slices `subset = val_rows[:ZERO_SHOT_VAL_LIMIT]` (first `500` rows of `data/val.jsonl`) and builds `label_set = set(labels)`.
2. **Tokenizer setup:**
   ```python
   tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
   tokenizer.pad_token = tokenizer.eos_token
   tokenizer.padding_side = "left"
   ```
   - **Why `padding_side="left"`:** Decoder-only causal LMs generate from the rightmost token; left-padding keeps batched prompts aligned at the generation boundary so `seq[prompt_len:]` cleanly extracts only newly generated tokens.
3. **Model setup (no training, `bf16`):**
   ```python
   model = AutoModelForCausalLM.from_pretrained(
       MODEL_NAME,
       torch_dtype=torch.bfloat16,
       device_map="auto",
   )
   model.eval()
   ```
4. **Batched greedy decoding (`batch_size = 16`):**
   - Runs under `with torch.no_grad():`.
   - Tokenizes `[r["prompt"] for r in batch]` with `return_tensors="pt", padding=True` and moves tensors `.to(model.device)`.
   - Records `prompt_len = inputs["input_ids"].shape[1]`.
   - Calls:
     ```python
     out_ids = model.generate(
         **inputs,
         max_new_tokens=MAX_NEW_TOKENS,
         do_sample=False,
         pad_token_id=tokenizer.pad_token_id,
         eos_token_id=tokenizer.eos_token_id,
     )
     ```
   - Decodes `seq[prompt_len:]` with `skip_special_tokens=True` and normalizes via `clean_prediction(decoded)`.
5. **Honest generative scoring (`valid_label_rate` + `__INVALID__` sentinel):**
   - `valid_count = sum(1 for p in preds if p in label_set)`
   - `y_pred_scored = [p if p in label_set else "__INVALID__" for p in preds]`
   - **Why `"__INVALID__"`:** Off-label or unparseable generations must penalize `macro_f1` without creating extra classes in `f1_score(..., labels=labels, average="macro", zero_division=0)`.
   - Returns:
     - `"split"`: `f"val ({len(subset)})"` (`"val (500)"`)
     - `"accuracy"`: `round(float(accuracy_score(y_true, preds)), 4)`
     - `"macro_f1"`: `round(float(f1_score(y_true, y_pred_scored, labels=labels, average="macro", zero_division=0)), 4)`
     - `"valid_label_rate"`: `round(valid_count / len(subset), 4)`

### 2.4 Output Artifact & Exact Schema (`outputs/results.json`)
`main()` creates `OUTPUTS_DIR` (`OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)`), loads `data/labels.json`, `data/train.jsonl`, and `data/val.jsonl`, runs both baselines, and writes `outputs/results.json`:
```json
{
  "baselines_val": {
    "tfidf_logreg": {
      "split": "val (1003)",
      "accuracy": 0.0,
      "macro_f1": 0.0,
      "valid_label_rate": 1.0
    },
    "base_qwen3_zeroshot": {
      "split": "val (500)",
      "accuracy": 0.0,
      "macro_f1": 0.0,
      "valid_label_rate": 0.0
    }
  }
}
```
*(Placeholder `0.0` values illustrate field types only; actual metrics are populated at runtime by `src/baseline.py`.)*

### 2.5 Edge Cases, Failure Modes & Downstream Contracts
1. **Error paths & guards:**
   - **Missing Day 1 artifacts:** `main()` reads `DATA_DIR / "labels.json"`, `DATA_DIR / "train.jsonl"`, and `DATA_DIR / "val.jsonl"` directly and raises `FileNotFoundError` if Day 1 was skipped.
   - **Right-padding bug in batched generation:** Omitting `tokenizer.padding_side = "left"` would insert pad tokens between shorter prompts and their generated completions, corrupting `seq[prompt_len:]` decoding.
   - **Unclosed `<think>` or multi-line chatter:** Handled honestly by `clean_prediction()` (strips closed `<think>...</think>`, quotes, backticks, and takes the first non-empty line while preserving `Refund_not_showing_up` and `reverted_card_payment?`). Invalid strings remain non-canonical and lower `valid_label_rate`.
   - **Overwriting `final_test` if re-run later:** `baseline.py` writes a fresh `{"baselines_val": ...}` dictionary to `outputs/results.json`. Never re-run `baseline.py` after Day 5 `evaluate.py` has added `final_test`, or `final_test` will be overwritten.
2. **Downstream contracts:**
   - `src/train.py`: Enforces `(OUTPUTS_DIR / "results.json").exists()` before Day 3 `--smoke` or Day 4 full training can start.
   - `src/evaluate.py`: Reads `outputs/results.json` and preserves `"baselines_val"` while adding `"final_test"`.

---

## 3. Step-by-Step Day 2 Execution Runbook

### Step 2.1 — Pre-Flight CPU Unit Tests (Mocked, Zero GPU/Disk Writes)
Run the offline CPU tests covering `clean_prediction()` and `run_tfidf_baseline()` from the repository root:
```bash
cd /mnt/c/Users/hrush/OneDrive/Desktop/LoRA
CUDA_VISIBLE_DEVICES="" ~/.venvs/lora-banking77/bin/pytest -v tests/test_baseline_and_eval.py -k "clean_prediction or tfidf"
```
**Expected outcome:** Both tests pass on CPU without touching `lora-banking77/outputs/`.

---

### Step 2.2 — Run Pre-Training Baselines (`src/baseline.py`)
Run `src/baseline.py` with HF cache on Linux ext4:
```bash
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
cd /mnt/c/Users/hrush/OneDrive/Desktop/LoRA/lora-banking77

~/.venvs/lora-banking77/bin/python src/baseline.py
```
**Expected stdout:**
- `Running Baseline 1: TF-IDF + Logistic Regression...`
- `Running Baseline 2: Base Qwen/Qwen3-0.6B zero-shot on 500 val...`
- `Saved baselines to .../lora-banking77/outputs/results.json:` followed by the formatted JSON metrics.

---

### Step 2.3 — Post-Run Artifact & Integrity Verification
Verify `outputs/results.json` schema, split names, metric bounds, and that `data/test.jsonl` was not modified:
```bash
CUDA_VISIBLE_DEVICES="" ~/.venvs/lora-banking77/bin/python -c "
import json, sys
sys.path.insert(0, '/mnt/c/Users/hrush/OneDrive/Desktop/LoRA/lora-banking77/src')
from utils import OUTPUTS_DIR

res = json.loads((OUTPUTS_DIR / 'results.json').read_text(encoding='utf-8'))
assert 'baselines_val' in res and 'final_test' not in res
bv = res['baselines_val']
assert set(bv.keys()) == {'tfidf_logreg', 'base_qwen3_zeroshot'}

tfidf = bv['tfidf_logreg']
assert tfidf['split'] == 'val (1003)'
assert tfidf['valid_label_rate'] == 1.0
assert 0.0 <= tfidf['accuracy'] <= 1.0 and 0.0 <= tfidf['macro_f1'] <= 1.0

qwen = bv['base_qwen3_zeroshot']
assert qwen['split'] == 'val (500)'
for k in ('accuracy', 'macro_f1', 'valid_label_rate'):
    assert 0.0 <= qwen[k] <= 1.0

print('Day 2 baselines_val verified:', res)
"
```

---

### Step 2.4 — CWD-Independence & Import Check
Confirm `src/baseline.py` compiles and resolves `utils` identically from both the repository root and `lora-banking77/` (note: `baseline.py` has no CLI flags, so check import without executing `main()`):
```bash
cd /mnt/c/Users/hrush/OneDrive/Desktop/LoRA
~/.venvs/lora-banking77/bin/python -c "import sys; sys.path.insert(0, 'lora-banking77'); import src.baseline as b; assert str(b.OUTPUTS_DIR).endswith('/lora-banking77/outputs')"

cd /mnt/c/Users/hrush/OneDrive/Desktop/LoRA/lora-banking77
~/.venvs/lora-banking77/bin/python -c "import sys; sys.path.insert(0, 'src'); import baseline as b; assert str(b.OUTPUTS_DIR).endswith('/lora-banking77/outputs')"
echo 'Day 2 CWD-independence check OK'
```

---

## 4. Day 2 Gate Check Summary Table

| Gate | Runs On | What It Proves | Blocking? |
|---|---|---|---|
| **G2.1 Pre-Flight CPU Tests** | CPU | `clean_prediction()` and `run_tfidf_baseline()` pass on synthetic data | Yes |
| **G2.2 TF-IDF + LogReg Baseline** | CPU | `tfidf_logreg` metrics recorded on `val (1003)` with `valid_label_rate == 1.0` | Yes |
| **G2.3 Base Qwen3 Zero-Shot** | GPU | `Qwen/Qwen3-0.6B` loads in `bf16`, runs greedy batched inference on `val (500)`, and records honest metrics | Yes |
| **G2.4 `results.json` Gate Ready** | CPU | `outputs/results.json` exists with valid `baselines_val` schema, unblocking `src/train.py` | Yes |

---

## 5. Day 2 Explain-Back Questions (Answer Before Moving to Day 3)

1. **Why must baselines be recorded *before* LoRA training starts?**
   - Recording baselines first prevents post-hoc rationalization and proves honestly whether LoRA fine-tuning improved over both a strong classical baseline (TF-IDF + Logistic Regression) and the frozen base LLM (`Qwen/Qwen3-0.6B` zero-shot). `src/train.py` enforces this in code by raising `FileNotFoundError` if `outputs/results.json` is missing.
2. **Why do we measure `valid_label_rate` in addition to `accuracy` for a generative LLM?**
   - Unlike Logistic Regression (which is constrained to the 77 training classes), a generative causal LM can emit explanations, extra words, or invented labels. `valid_label_rate` measures how often the model obeys the 77-intent output contract, while mapping invalid outputs to `"__INVALID__"` ensures they penalize `macro_f1` honestly.
3. **Why does `run_base_qwen_zeroshot()` set `tokenizer.padding_side = "left"` and `do_sample=False`?**
   - Causal LMs generate tokens to the right of the prompt; left-padding aligns the end of every prompt in a batch so `seq[prompt_len:]` extracts only generated tokens. Greedy decoding (`do_sample=False`, `max_new_tokens=20`) makes the baseline deterministic and directly comparable to Day 5 evaluation (`src/evaluate.py`).
