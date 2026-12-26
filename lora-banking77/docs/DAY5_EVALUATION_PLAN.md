# Day 5 Implementation Plan: Single Final Evaluation (`src/evaluate.py`)

> Historical design notes. For current results, commands and release behavior, see the [project README](../../README.md).


> **Purpose:** Unseal `data/test.jsonl` (`3,080` queries) **once**, evaluate frozen Base `Qwen/Qwen3-0.6B` (zero-shot) vs. `Qwen/Qwen3-0.6B + LoRA` (`outputs/adapter/`) under identical greedy decoding, record exact-match Accuracy, Macro-F1, and Valid-Label Rate in `outputs/results.json`, save `10` real failure examples to `outputs/failures.json`, and update `README.md` with honest measured numbers.
> **Rule:** `data/test.jsonl` is evaluated **only once** after all training and hyperparameter decisions are final. Never tune on `test.jsonl`, never re-train to chase test metrics, and never invent or hardcode numbers in `README.md`.

---

## 1. Prerequisites & Current Workspace State

Before running Day 5 steps, confirm Days 0–4 are complete:
- **Virtual environment (Linux ext4):** `~/.venvs/lora-banking77` (Python `3.12.16`) with `torch==2.11.0+cu128`, `transformers`, `peft`, `trl`, `datasets`, `accelerate`, `scikit-learn`, `fastapi`, `uvicorn`, `pytest`, `httpx`.
- **Environment variables (avoid OneDrive `/mnt/c` I/O churn):**
  ```bash
  export HF_HOME="$HOME/.cache/huggingface"
  export TOKENIZERS_PARALLELISM=false
  ```
- **Hardware target:** NVIDIA GeForce RTX 5060 (`8` GB VRAM) and `16` GB system RAM.
- **Required artifacts in `lora-banking77/`:**
  - `src/utils.py` (`50` lines) and `src/evaluate.py` (`157` lines) are implemented.
  - `data/labels.json` (`77` canonical intents) and `data/test.jsonl` (`3,080` sealed test rows, untouched since Day 1).
  - `outputs/results.json` containing `baselines_val` (`tfidf_logreg`, `base_qwen3_zeroshot`) from Day 2.
  - `outputs/adapter/` containing the trained full 3-epoch LoRA adapter (`adapter_model.safetensors`, `adapter_config.json`) from Day 4.
  - Offline CPU unit tests live in `../tests/test_baseline_and_eval.py`.

---

## 2. Detailed Design: `lora-banking77/src/evaluate.py`

### 2.1 Adapter Gate, Constants & Data Loading
`src/evaluate.py` defines:
```python
ADAPTER_DIR = OUTPUTS_DIR / "adapter"
MAX_NEW_TOKENS = 20
BATCH_SIZE = 16
```
- **Adapter existence gate:** `main()` verifies `ADAPTER_DIR.exists()` before loading weights or unsealing `data/test.jsonl`, raising `FileNotFoundError` if `src/train.py` has not been run.
- **Inputs:**
  - `labels = json.loads((DATA_DIR / "labels.json").read_text(encoding="utf-8"))` (`77` canonical strings)
  - `test_rows = load_jsonl(DATA_DIR / "test.jsonl")` (`3,080` dicts with `text`, `label`, `prompt`, `completion`)

### 2.2 Tokenizer & Left-Padding for Batched Generation
```python
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"
```
- **Why `padding_side = "left"`:** During batched causal-LM `model.generate()`, variable-length prompts are padded to the longest prompt in the batch (`BATCH_SIZE = 16`, `193` batches total for `3,080` rows). Left-padding keeps the `<|im_start|>assistant\n<think>\n\n</think>\n\n` generation suffix flush at index `prompt_len - 1`, so newly generated tokens start cleanly at `seq[prompt_len:]` (`prompt_len = inputs["input_ids"].shape[1]`).

### 2.3 Sequential Model Passes & Explicit Memory Cleanup (`free_gpu_memory`)
To stay safely within `8` GB VRAM and `16` GB system RAM, `main()` never holds both models in memory simultaneously:
1. **Pass 1/2 — Frozen Base `Qwen/Qwen3-0.6B` (zero-shot):**
   - Loads `AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, device_map="auto")`.
   - Calls `base_metrics, base_preds = evaluate_model(base_model, tokenizer, test_rows, labels)`.
   - Releases weights via `free_gpu_memory(base_model)` (`del obj`, `gc.collect()`, `torch.cuda.empty_cache()`).
2. **Pass 2/2 — `Qwen/Qwen3-0.6B + LoRA` (`outputs/adapter/`):**
   - Loads `lora_base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, device_map="auto")`.
   - Wraps with `lora_model = PeftModel.from_pretrained(lora_base, str(ADAPTER_DIR))`.
   - Calls `lora_metrics, lora_preds = evaluate_model(lora_model, tokenizer, test_rows, labels)`.
   - Releases weights via `free_gpu_memory(lora_model, lora_base)`.

### 2.4 Identical Greedy Decoding (`evaluate_model`)
Both Base and LoRA models are scored by the exact same `evaluate_model()` function:
- Sets `model.eval()` and runs inside `with torch.no_grad():`.
- Generates deterministically in batches of `16`:
  ```python
  out_ids = model.generate(
      **inputs,
      max_new_tokens=MAX_NEW_TOKENS,  # 20
      do_sample=False,
      pad_token_id=tokenizer.pad_token_id,
      eos_token_id=tokenizer.eos_token_id,
  )
  ```
- Decodes `seq[prompt_len:]` with `skip_special_tokens=True` and normalizes via `utils.clean_prediction()` (strips `<think>...</think>` blocks, whitespace, quotes, and backticks while preserving exact casing/punctuation for `Refund_not_showing_up` and `reverted_card_payment?`).

### 2.5 Evaluation Metrics & Honest Invalid-Output Penalization
```python
y_true = [r["label"] for r in rows]
valid_count = sum(1 for p in preds if p in label_set)
# Map invalid generations to "__INVALID__" so they penalize macro-F1 honestly.
y_pred_scored = [p if p in label_set else "__INVALID__" for p in preds]

metrics = {
    "split": f"test ({len(rows)})",
    "accuracy": round(float(accuracy_score(y_true, preds)), 4),
    "macro_f1": round(
        float(
            f1_score(
                y_true, y_pred_scored, labels=labels, average="macro", zero_division=0
            )
        ),
        4,
    ),
    "valid_label_rate": round(valid_count / len(rows), 4),
}
```
- **Why map invalid predictions to `"__INVALID__"`:** `f1_score(..., labels=labels, average="macro", zero_division=0)` computes unweighted F1 across all `77` canonical intents (`labels`). Mapping out-of-vocabulary strings to `"__INVALID__"` ensures invalid generations are never matched to a real class while still reducing recall for the true class.
- **Honesty boundary:** No fuzzy matching or label repair is used; exact string match is required.

### 2.6 Failure Collection (`outputs/failures.json`) & Results Persistence (`outputs/results.json`)
- **Failure examples (`outputs/failures.json`):** Collects up to `10` real test examples where `lora_p != row["label"]`, recording:
  ```json
  {
    "text": "...",
    "true_label": "...",
    "base_prediction": "...",
    "lora_prediction": "..."
  }
  ```
- **Results update (`outputs/results.json`):** Loads existing `outputs/results.json` (preserving `baselines_val` from Day 2) and writes `results["final_test"]`:
  ```json
  "final_test": {
    "base_qwen3_zeroshot": { "split": "test (3080)", "accuracy": ..., "macro_f1": ..., "valid_label_rate": ... },
    "lora_qwen3": { "split": "test (3080)", "accuracy": ..., "macro_f1": ..., "valid_label_rate": ... }
  }
  ```

### 2.7 `README.md` Results Table Update Rules
`README.md` currently holds blank placeholders (`___%`, `___`) under `## Results (3,080 Sealed Test Set — Leave Blank Until Eval)`. After `src/evaluate.py` finishes:
1. Populate **Base `Qwen3-0.6B` (zero-shot)** and **`Qwen3-0.6B` + LoRA (ours)** directly from `outputs/results.json["final_test"]` (formatted consistently, e.g., `round(val * 100, 2)` or `1` decimal place matching `%` / decimal F1, with no rounded-up or invented digits).
2. For **TF-IDF + Logistic Regression**, record the measured value from `outputs/results.json["baselines_val"]["tfidf_logreg"]` and explicitly note in the **Notes** column that it was measured on `val (1,003)` (since `evaluate.py` evaluates only Base vs. LoRA on `test.jsonl`). Never fabricate a test-set TF-IDF score.
3. Update the section heading to remove `— Leave Blank Until Eval` once real numbers are filled in.

### 2.8 Edge Cases & Failure Modes
1. **Missing `outputs/adapter/`:** `evaluate.py` raises `FileNotFoundError` before unsealing `data/test.jsonl`.
2. **Missing `outputs/results.json` before eval:** `evaluate.py` defaults to `{}` if `results.json` is absent; verify `baselines_val` is present beforehand so Day 2 baselines are preserved alongside `final_test`.
3. **Unclosed `<think>` or empty generation:** `clean_prediction()` returns non-canonical text or `""`, which fails `p in label_set` and is counted as invalid (`valid_label_rate`) and wrong (`accuracy`, `macro_f1`).
4. **Fewer than 10 failures:** Loop terminates naturally after scanning all `3,080` rows if fewer than `10` errors occur.

---

## 3. Step-by-Step Day 5 Execution Runbook

### Step 5.1 — Pre-Flight CPU Unit Tests & CLI Check
Verify `clean_prediction()`, `evaluate_model()`, `free_gpu_memory()`, `outputs/failures.json` capping at `10`, and `outputs/results.json` preservation on mocked CPU tests:
```bash
cd <repository>
CUDA_VISIBLE_DEVICES="" ~/.venvs/lora-banking77/bin/pytest -v tests/test_baseline_and_eval.py
~/.venvs/lora-banking77/bin/python -m py_compile lora-banking77/src/evaluate.py
```

---

### Step 5.2 — Pre-Evaluation Artifact & Baseline Check
Confirm `outputs/adapter/` (from Day 4), `outputs/results.json` (`baselines_val` from Day 2), `data/labels.json` (`77`), and `data/test.jsonl` (`3,080`) are all in place before unsealing `test.jsonl`:
```bash
CUDA_VISIBLE_DEVICES="" ~/.venvs/lora-banking77/bin/python -c "
import json
import sys
sys.path.insert(0, '<repository>/lora-banking77/src')
from utils import DATA_DIR, OUTPUTS_DIR, load_jsonl

assert (OUTPUTS_DIR / 'adapter' / 'adapter_model.safetensors').exists(), 'Missing trained adapter'
res = json.loads((OUTPUTS_DIR / 'results.json').read_text(encoding='utf-8'))
assert 'baselines_val' in res, 'Missing baselines_val in outputs/results.json'
labels = json.loads((DATA_DIR / 'labels.json').read_text(encoding='utf-8'))
assert len(labels) == 77
test_rows = load_jsonl(DATA_DIR / 'test.jsonl')
assert len(test_rows) == 3080
print('Pre-eval gate OK: adapter ready, baselines_val present, 3080 sealed test rows ready')
"
```

---

### Step 5.3 — Run Single Final Evaluation (`src/evaluate.py`)
*(Requires explicit user approval before running GPU inference if executed by an assistant.)*
```bash
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
cd <repository>/lora-banking77

~/.venvs/lora-banking77/bin/python src/evaluate.py
```
**Expected stdout:**
- `1/2 Evaluating Base Qwen/Qwen3-0.6B on 3080 sealed test queries...`
- `2/2 Evaluating LoRA adapter (.../outputs/adapter) on 3080 sealed test queries...`
- `Saved final test metrics to outputs/results.json and 10 failures to outputs/failures.json` followed by the JSON `final_test` block.

---

### Step 5.4 — Post-Run Verification & `README.md` Update
Verify `outputs/results.json` preserved `baselines_val` and added `final_test`, inspect `outputs/failures.json` (`10` records), and then update `README.md` with the exact measured numbers:
```bash
CUDA_VISIBLE_DEVICES="" ~/.venvs/lora-banking77/bin/python -c "
import json
import sys
sys.path.insert(0, '<repository>/lora-banking77/src')
from utils import OUTPUTS_DIR

res = json.loads((OUTPUTS_DIR / 'results.json').read_text(encoding='utf-8'))
assert 'baselines_val' in res and 'final_test' in res
ft = res['final_test']
assert set(ft.keys()) == {'base_qwen3_zeroshot', 'lora_qwen3'}
for k in ('base_qwen3_zeroshot', 'lora_qwen3'):
    assert ft[k]['split'] == 'test (3080)'
    assert set(ft[k].keys()) == {'split', 'accuracy', 'macro_f1', 'valid_label_rate'}

failures = json.loads((OUTPUTS_DIR / 'failures.json').read_text(encoding='utf-8'))
assert 0 <= len(failures) <= 10
if failures:
    assert set(failures[0].keys()) == {'text', 'true_label', 'base_prediction', 'lora_prediction'}

print('=== final_test ===')
print(json.dumps(ft, indent=2))
print(f'=== failures ({len(failures)} saved) ===')
for i, f in enumerate(failures, 1):
    print(f'{i}. true={f[\"true_label\"]} | lora={f[\"lora_prediction\"]} | base={f[\"base_prediction\"]} | text={f[\"text\"][:80]!r}')
"
```
After inspecting the printed metrics and 10 failures, update the results table in `lora-banking77/README.md` using the exact measured numbers.

---

## 4. Day 5 Gate Check Summary Table

| Gate | Runs On | What It Proves | Blocking? |
|---|---|---|---|
| **G5.1 Pre-Flight CPU Tests** | CPU | `tests/test_baseline_and_eval.py` passes (`clean_prediction`, metrics, `failures.json` cap, `results.json` merge) | Yes |
| **G5.2 Pre-Eval Gate** | CPU | `outputs/adapter/` and `outputs/results.json["baselines_val"]` exist; `test.jsonl` has `3,080` rows | Yes |
| **G5.3 Single Final Eval** | GPU | `src/evaluate.py` scores Base vs. LoRA on `3,080` test rows with identical greedy decoding (`max_new_tokens=20`) | Yes |
| **G5.4 Artifacts & Failures** | CPU | `outputs/results.json["final_test"]` and `10` real failures in `outputs/failures.json` written and verified | Yes |
| **G5.5 Honest `README.md`** | Manual | `README.md` updated strictly with real measured numbers (no invented metrics, no re-training after seeing test) | Yes |

---

## 5. Day 5 Explain-Back Questions (Answer Before Moving to Day 6)

1. **Why is `macro_f1` useful alongside `accuracy` on 77 classes?**
   - Banking77 has uneven class frequencies in training (`35–187` rows/class). Accuracy weights every query equally (favoring frequent intents), whereas `macro_f1` averages F1 equally across all `77` canonical intents (`zero_division=0`), exposing whether the LoRA adapter fails on rare intents.
2. **Why do we touch `data/test.jsonl` only once at the very end, and why do we set `tokenizer.padding_side = "left"`?**
   - Evaluating `data/test.jsonl` (`3,080` rows) only once prevents test-set leakage and overfitting to the benchmark through iterative prompt/hyperparameter tweaking. Setting `padding_side = "left"` ensures batched `model.generate()` pads *before* the prompt so all rows end at `prompt_len` and `seq[prompt_len:]` cleanly slices only generated tokens.
3. **How does `evaluate.py` handle invalid model outputs (non-canonical intent strings) in `macro_f1` and `valid_label_rate`?**
   - Any cleaned prediction not in `set(labels)` (`77` intents) is counted as invalid in `valid_label_rate` and mapped to `"__INVALID__"` before `f1_score(..., labels=labels, average="macro", zero_division=0)`, penalizing accuracy and macro-F1 honestly without fuzzy label repair.
