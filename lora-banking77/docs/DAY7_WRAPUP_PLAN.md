# Day 7 Implementation Plan: Cleanup, Documentation Review & Local Wrap-Up

> **Purpose:** Perform final end-to-end verification of the automated CPU test suite, confirm all reported metrics in `README.md` match actual `outputs/results.json` and `outputs/failures.json` artifacts with zero fabricated numbers, audit repository hygiene and `.gitignore` compliance, and document the project's limitations and production trade-offs.  
> **Rule:** Never fabricate or round up metrics, never commit large weights (`outputs/adapter/`, `outputs/checkpoints/`) or generated datasets (`data/*.jsonl`), and never create a GitHub repo or run `git push` unless explicitly instructed.

---

## 1. Prerequisites & Current Workspace State

Before running Day 7 steps, confirm Days 0–6 are complete:
- **Virtual environment (Linux ext4):** `~/.venvs/lora-banking77` (Python `3.12.16`) with all `requirements.txt` packages installed.
- **Environment variables (avoid OneDrive `/mnt/c` I/O churn):**
  ```bash
  export HF_HOME="$HOME/.cache/huggingface"
  export TOKENIZERS_PARALLELISM=false
  ```
- **Expected completed artifacts in `lora-banking77/`:**
  - `data/labels.json`, `data/train.jsonl` (9,000), `data/val.jsonl` (1,003), `data/test.jsonl` (3,080 — evaluated once on Day 5).
  - `outputs/results.json` containing both `baselines_val` (`tfidf_logreg`, `base_qwen3_zeroshot`) and `final_test` (`base_qwen3_zeroshot`, `lora_qwen3`).
  - `outputs/failures.json` containing up to 10 real misclassified test examples (`text`, `true_label`, `base_prediction`, `lora_prediction`).
  - `outputs/adapter/` containing the trained LoRA adapter (`adapter_config.json`, `adapter_model.safetensors`).
  - `README.md` updated on Day 5 with measured evaluation numbers.

---

## 2. Detailed Design: Day 7 Verification & Wrap-Up Checks

### 2.1 Full Offline CPU Test Suite (`pytest`)
Run the entire CPU test suite from the repository root (`/mnt/c/Users/hrush/OneDrive/Desktop/LoRA`), where `pyproject.toml` configures `pythonpath = ["."]`, `testpaths = ["tests"]`, and `addopts = "-q"`:
- `tests/test_prepare_data.py`: `format_record()`, `--local-csv`, stratified split sizes (`seed=42`), zero overlap.
- `tests/test_baseline_and_eval.py`: `utils.clean_prediction()`, TF-IDF + LogisticRegression baseline, `evaluate.py` metrics & `failures.json` generation.
- `tests/test_train.py`: `outputs/results.json` baseline gate, locked LoRA config (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, 7 target modules), `SFTConfig` hyperparameters (`3` epochs or `1` with `--smoke`, `lr=2e-4`, `cosine`, `warmup_ratio=0.03`, `max_length=256`, `bf16=True`, `adamw_torch_fused`).
- `tests/test_app.py`: FastAPI `GET /`, `GET /health`, `POST /predict` (`200`, `422`, `503`).
- `lora-banking77/tests/test_day0_gate.py`: Core imports, `clean_prediction()`, Qwen3 tokenizer `-100` masking, FastAPI schema validation.

### 2.2 Documentation & Results Consistency Audit
Verify strict alignment between measured artifacts and `lora-banking77/README.md`:
1. **`outputs/results.json` completeness:**
   - `baselines_val.tfidf_logreg` (`split`, `accuracy`, `macro_f1`, `valid_label_rate`)
   - `baselines_val.base_qwen3_zeroshot` (`split`, `accuracy`, `macro_f1`, `valid_label_rate`)
   - `final_test.base_qwen3_zeroshot` (`split="test (3080)"`, `accuracy`, `macro_f1`, `valid_label_rate`)
   - `final_test.lora_qwen3` (`split="test (3080)"`, `accuracy`, `macro_f1`, `valid_label_rate`)
2. **`outputs/failures.json` integrity:**
   - JSON array of 1–10 real failure examples from `test.jsonl` where `lora_prediction != true_label`, each having keys `text`, `true_label`, `base_prediction`, `lora_prediction`.
3. **`README.md` honesty check:**
   - No `___%` or `___` placeholders remain in the `Results (3,080 Sealed Test Set)` table.
   - Reported Accuracy, Macro-F1, and Valid-Label Rate match `outputs/results.json` (and note clearly if TF-IDF + Logistic Regression was measured on `val (1003)` per `src/baseline.py`).
   - `AGENTS.md` compliance confirmed: `data/test.jsonl` touched once only by `src/evaluate.py`, no third-party adapter (`WaseemGh98/waseem-bankassist-qwen3-lora`) used as our model, no `AutoModelForSequenceClassification` head used.

### 2.3 Repository Hygiene & `.gitignore` Audit
`lora-banking77/.gitignore` intentionally excludes generated/heavy artifacts:
- `data/` (with `!data/.gitkeep` preserved)
- `outputs/adapter/` and `outputs/checkpoints/`
- `__pycache__/`, `*.py[cod]`, `.venv/`, `.pytest_cache/`

Verify that:
- No `.env` files, API keys, or tokens exist in the workspace.
- No large binary weights (`*.safetensors`, `*.bin`, `*.pt`) or `data/*.jsonl` files are tracked by Git if Git is initialized.
- Temporary scratch artifacts (e.g., `/tmp/sft_day1_check` from Day 1 verification) are cleaned up if desired.
- `git push` and remote repo creation are **not** run unless explicitly requested by the user.

### 2.4 Project Limitations & Production Trade-Offs (From `README.md`)
Document and review the **5 key limitations** of this classifier:
1. **Narrow domain:** Only classifies the 77 Banking77 intents; out-of-domain queries are forced into one of the 77 labels or fail validation (`valid: false`).
2. **Not a chatbot:** Outputs a single intent string, not conversational banking support.
3. **Confusable intents:** Even at 55–70% accuracy, ~1 in 3 queries with subtle phrasing differences (e.g., `card_arrival` vs. `card_delivery_estimate`) will be misclassified.
4. **Small base model:** Tied to `Qwen3-0.6B` capacity and English-only short customer queries.
5. **Traditional baseline trade-off:** TF-IDF + Logistic Regression is much faster and often competitive on closed-set keyword classification; this project showcases *generative LLM LoRA adaptation*, not beating linear models at any cost.

**When TF-IDF + Logistic Regression is better in production than a 0.6B LoRA model:**
- Closed-set, high-throughput, low-latency CPU routing where `valid_label_rate = 100.0%` is guaranteed by construction (a linear classifier can only output one of the 77 known classes), millisecond CPU inference is required without GPU VRAM (`~1.2 GB` `bf16` + KV cache), and training/retraining must take seconds rather than GPU minutes.
- Conversely, LoRA on a generative LLM is preferred when you need unified prompt-based interfaces, semantic generalization beyond exact n-gram overlap, or future multi-task/generative extensions.

---

## 3. Step-by-Step Day 7 Execution Runbook

### Step 7.1 — Re-Run Full Automated CPU Test Suite
Run all CPU unit and API tests from the repository root:
```bash
cd /mnt/c/Users/hrush/OneDrive/Desktop/LoRA
CUDA_VISIBLE_DEVICES="" ~/.venvs/lora-banking77/bin/pytest -v
CUDA_VISIBLE_DEVICES="" ~/.venvs/lora-banking77/bin/pytest -v lora-banking77/tests/test_day0_gate.py
```
**Expected outcome:** Every test in `tests/` (`test_prepare_data.py`, `test_baseline_and_eval.py`, `test_train.py`, `test_app.py`) and `lora-banking77/tests/test_day0_gate.py` passes with 0 failures.

---

### Step 7.2 — Verify `outputs/results.json`, `outputs/failures.json`, and `README.md` Consistency
Run an automated consistency check confirming real numbers exist, no `___` placeholders remain in `README.md`, and `failures.json` has valid schema:
```bash
cd /mnt/c/Users/hrush/OneDrive/Desktop/LoRA/lora-banking77
~/.venvs/lora-banking77/bin/python -c "
import json
from pathlib import Path

results = json.loads(Path('outputs/results.json').read_text(encoding='utf-8'))
assert 'baselines_val' in results and 'final_test' in results, f'Missing sections: {results.keys()}'
for key in ('tfidf_logreg', 'base_qwen3_zeroshot'):
    assert key in results['baselines_val'], f'Missing baseline: {key}'
for key in ('base_qwen3_zeroshot', 'lora_qwen3'):
    m = results['final_test'][key]
    assert m['split'] == 'test (3080)', f'Unexpected split for {key}: {m}'
    assert 0.0 <= m['accuracy'] <= 1.0 and 0.0 <= m['macro_f1'] <= 1.0 and 0.0 <= m['valid_label_rate'] <= 1.0

failures = json.loads(Path('outputs/failures.json').read_text(encoding='utf-8'))
assert isinstance(failures, list) and 1 <= len(failures) <= 10, f'Unexpected failures count: {len(failures)}'
for item in failures:
    assert set(item.keys()) == {'text', 'true_label', 'base_prediction', 'lora_prediction'}
    assert item['lora_prediction'] != item['true_label']

readme = Path('README.md').read_text(encoding='utf-8')
assert '___' not in readme, 'README.md still contains blank ___ placeholders!'

print('Consistency check OK:', json.dumps(results, indent=2))
print(f'Failures inspected: {len(failures)} real examples')
"
```

---

### Step 7.3 — Repository Hygiene & `.gitignore` Audit
Check for accidental secrets, large tracked artifacts, or leftover cache/temp files:
```bash
cd /mnt/c/Users/hrush/OneDrive/Desktop/LoRA

# 1. Inspect large files (>10MB) across the workspace (should only be inside ignored outputs/adapter or outputs/checkpoints)
find lora-banking77 -type f -size +10M

# 2. Check for any .env or credential files
find . -maxdepth 3 -name ".env*" -o -name "*credentials*" -o -name "*.pem"

# 3. If inside a git repository, verify ignored artifacts are not tracked
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git status --short
  git ls-files | grep -E '(^|/)data/.*\.jsonl$|outputs/adapter/|outputs/checkpoints/|\.safetensors$' || echo 'No large weights or JSONL splits tracked in git'
fi
```

---

### Step 7.4 — Optional Local Cache Cleanup
Remove Python/pytest cache directories and temporary Day 1 check directories without deleting `outputs/results.json`, `outputs/failures.json`, or `outputs/adapter/`:
```bash
cd /mnt/c/Users/hrush/OneDrive/Desktop/LoRA
rm -rf /tmp/sft_day1_check .pytest_cache lora-banking77/.pytest_cache
find lora-banking77 tests -type d -name "__pycache__" -exec rm -rf {} +
echo 'Cache cleanup complete'
```
*(Re-run `CUDA_VISIBLE_DEVICES="" ~/.venvs/lora-banking77/bin/pytest -q` once after cleanup if you want a final green test run on record.)*

---

## 4. Day 7 Gate Check Summary Table

| Gate | Runs On | What It Proves | Blocking? |
|---|---|---|---|
| **G7.1 Full CPU `pytest` Suite** | CPU | All unit and FastAPI tests pass from repo root and `test_day0_gate.py` | Yes |
| **G7.2 Results & `README.md` Sync** | CPU | `outputs/results.json`, `outputs/failures.json`, and `README.md` contain real, matching metrics with zero `___` placeholders | Yes |
| **G7.3 Repo Hygiene & `.gitignore`** | CPU | No secrets, no tracked `data/*.jsonl` or `outputs/adapter/` weights, no unapproved `git push` | Yes |
| **G7.4 Integrity Compliance** | Process | `data/test.jsonl` evaluated once; no third-party adapters or sequence-classification heads used | Yes |
| **G7.5 Wrap-Up & Explain-Back** | Process | 5 limitations and TF-IDF vs. LoRA production trade-offs clearly understood | Yes |

---

## 5. Day 7 Explain-Back Questions (Final Review)

1. **What are the 5 key limitations of this classifier?**
   - (1) **Narrow domain:** limited to the 77 Banking77 intents; out-of-domain queries are forced into one of the 77 labels or fail validation. (2) **Not a chatbot:** outputs only a single intent string, not conversational support. (3) **Confusable intents:** even at 55–70% accuracy, closely related intents (e.g., `card_arrival` vs. `card_delivery_estimate`) still misclassify. (4) **Small base model:** bounded by `Qwen3-0.6B` capacity and English-only short customer queries. (5) **Traditional baseline trade-off:** TF-IDF + Logistic Regression is much faster and often competitive on closed-set keyword classification.
2. **When would TF-IDF + Logistic Regression be a better choice in production than a 0.6B LoRA model?**
   - When serving a fixed, closed label set on CPU with strict millisecond latency, tight memory/cost budgets (no GPU VRAM needed), and a requirement for `100.0%` valid-label rate by construction—especially when keyword/n-gram features already separate most classes cleanly.
3. **Why do we exclude `data/*.jsonl`, `outputs/adapter/`, and `outputs/checkpoints/` in `.gitignore` while keeping `outputs/results.json` and `outputs/failures.json`?**
   - `data/*.jsonl` can be deterministically recreated by `src/prepare_data.py` (`seed=42`), and `outputs/adapter/` / `outputs/checkpoints/` contain large binary model weights recreated by `src/train.py`. Keeping `outputs/results.json` and `outputs/failures.json` preserves lightweight, auditable proof of measured baselines, final test scores, and real error analysis.
