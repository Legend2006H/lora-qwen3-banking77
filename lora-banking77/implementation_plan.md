# Implementation Specification & Plan: LoRA Fine-Tuning Qwen3-0.6B on Banking77

> **Status:** Planning & Research Complete — **Awaiting User Approval**  
> **Scope:** Read-only specification. Zero repository files have been created or modified, zero packages installed, and zero training/serving runs executed.  
> **Target Workspace:** `/mnt/c/Users/hrush/OneDrive/Desktop/LoRA` (local-only repository; no remote GitHub push)

---

## 1. Current Workspace & Environment Assessment

### 1.1 Observed Workspace Contents (`/mnt/c/Users/hrush/OneDrive/Desktop/LoRA`)
| Path | Size / Count | Observed Details |
|---|---:|---|
| `lora-qwen3-banking77-what-we-are-building.md` | 7,460 B | Problem statement, objectives, hyperparameters, integrity rules, limitations |
| `DATA/banking77-train.csv` | 839,073 B | 10,003 rows, columns `['text', 'category']`, 77 unique intents (35–187 rows/class), 0 empty values, max text length 433 chars / 79 words |
| `DATA/banking77-test.csv` | 239,961 B | 3,080 rows, columns `['text', 'category']`, 77 unique intents (exactly 40 rows/class), 0 empty values, max text length 368 chars / 69 words |
| `.git/` | Present | Already initialized on branch `main` at commit `0f4dab4` (`data: add banking77 train and test datasets and project overview documentation`), with `origin` remote configured (`https://github.com/Legend2006H/LORA-the-AUTOMATION-GOAT-OF-THE-AI.git`) |

**Dataset Integrity Observations (Verified Read-Only):**
- Both CSVs share the exact same 77 canonical intent labels (`train_labels == test_labels`).
- **Label casing & punctuation quirks:** Two canonical Banking77 labels contain non-lowercase/punctuation characters: `Refund_not_showing_up` (capital `R`) and `reverted_card_payment?` (trailing `?`). All label validation and exact-match scoring must preserve and compare against the exact canonical 77-label set rather than blindly lowercasing or stripping punctuation.
- **Inherent upstream overlap:** `0` exact verbatim query overlaps between `banking77-train.csv` and `banking77-test.csv`; `6` query strings match after whitespace stripping (differing only by leading/trailing newlines, e.g., `"\nHow do I unblock my PIN?"` vs `"How do I unblock my PIN?"` — an inherent property of `PolyAI/banking77`). These files must not be deduplicated/altered silently; Phase 1 will verify parity with `PolyAI/banking77` and document this upstream property transparently.

### 1.2 Hardware, OS, Storage & GPU Readiness
| Component | Observed State | Implication for Plan |
|---|---|---|
| **OS** | WSL2 Linux (`6.18.58.1-microsoft-standard-WSL2`), `x86_64` | Standard Linux Python/CUDA wheels work; Windows NTFS (`/mnt/c`) I/O is slower than ext4 (`/`) |
| **GPU** | `NVIDIA GeForce RTX 5060` (Blackwell, compute capability `sm_120`) | Requires PyTorch built with CUDA 12.8+ (`cu128` or `cu130`) for native `sm_120` kernels |
| **VRAM** | `8151 MiB` total; `~1188 MiB` used by `/Xwayland`; **`~6963 MiB` free** | Training + inference must fit comfortably within ~6.9 GB free VRAM (`bf16`, `max_length=256`, micro-batch 4 + grad accum 8, gradient checkpointing) |
| **Host RAM (WSL2)** | `7.6 GiB` total (`~6.6 GiB` available), `2.0 GiB` swap | Avoid holding two GPU/CPU model instances simultaneously and avoid gathering full fp32 eval logits (`per_device_eval_batch_size=4`, `prediction_loss_only=True`, `low_cpu_mem_usage=True`, explicit `del model; gc.collect(); torch.cuda.empty_cache()` between models) |
| **Driver / CUDA** | Driver `620.67.01`, KMD `621.01`, CUDA UMD `13.5`, no `nvcc` | No CUDA toolkit compilation needed when using prebuilt PyTorch CUDA wheels (`cu128`/`cu130`); `nvcc` is not required for standard `peft`/`trl`/`transformers` |
| **Storage** | `/` (ext4): **942 GB free**; `/mnt/c` (OneDrive NTFS): **60 GB free** | Keep `.venv` and `~/.cache/huggingface` on Linux ext4 (e.g., `~/.venvs/lora-banking77` and `~/.cache/huggingface`) to avoid slow cross-FS I/O and OneDrive sync churn of GB-scale venv/weight files |

### 1.3 Python, Tooling & Hugging Face Readiness
- **System Python:** `/usr/bin/python3` is `Python 3.14.4` with **zero** ML/web packages installed (`torch`, `transformers`, `peft`, `trl`, `datasets`, `accelerate`, `sklearn`, `fastapi`, `uvicorn`, `pytest`, `pandas`, `huggingface_hub` all absent).
- **Package Manager:** `uv 0.13.6` is installed and can provision an isolated `Python 3.12` virtual environment (recommended for maximum wheel compatibility across `torch`, `trl`, `peft`, `scikit-learn`) with `cu128`/`cu130` PyTorch wheels.
- **Git:** `git 2.53.0` is installed.
- **Hugging Face Access & Model Findings (`Qwen/Qwen3-0.6B` inspected via HTTP metadata):**
  - `config.json`: `Qwen3ForCausalLM`, `bfloat16`, `vocab_size=151936`, `hidden_size=1024`, `intermediate_size=3072`, `num_hidden_layers=28`, `num_attention_heads=16`, `num_key_value_heads=8`, `max_position_embeddings=40960`.
  - `tokenizer_config.json`: `eos_token="<|im_end|>"`, `pad_token="<|endoftext|>"`.
  - **Critical `chat_template` finding:** Qwen3-0.6B's Jinja `chat_template` automatically wraps the final assistant turn in `<think>\n\n</think>\n\n{content}<|im_end|>\n` during training formatting, and during inference (`add_generation_prompt=True`) **requires `enable_thinking=False`** to emit `<|im_start|>assistant\n<think>\n\n</think>\n\n` instead of entering open-ended `<think>...</think>` reasoning mode. Furthermore, the template lacks `{% generation %}` tags, so TRL's `assistant_only_loss=True` on raw `messages` cannot be relied upon blindly; we must use TRL's explicit `prompt` / `completion` dataset format (or explicit token-level label masking verified by unit test) so loss is computed **only** on the intent label + `<|im_end|>`.

### 1.4 Concrete Setup Prerequisites Before Phase 1
1. User approval of this specification.
2. Create an isolated `Python 3.12` virtual environment on Linux ext4 (`~/.venvs/lora-banking77`) via `uv`.
3. Install CUDA-enabled PyTorch (`--index-url https://download.pytorch.org/whl/cu128` or `cu130` for Blackwell `sm_120`), `transformers`, `peft`, `trl`, `datasets`, `accelerate`, `scikit-learn`, `pandas`, `joblib`, `fastapi`, `uvicorn`, `httpx`, `pytest`, and `huggingface_hub`.
4. Verify `torch.cuda.is_available()`, `sm_120` tensor execution, `torch.cuda.is_bf16_supported()`, and download/cache `Qwen/Qwen3-0.6B` to Linux ext4 (`~/.cache/huggingface`).
5. Verify the existing local Git repository in `/mnt/c/Users/hrush/OneDrive/Desktop/LoRA` (branch `main`), add a strict `.gitignore`, and keep all workflow commits strictly **local only (no `git push` to `origin` / GitHub)**.

---

## 2. Proposed Local-Only Repository Layout

All source code, configs, evaluation summaries, and documentation live in `/mnt/c/Users/hrush/OneDrive/Desktop/LoRA`, while large/volatile caches (`.venv`, HF model weights) stay on Linux ext4.

```text
/mnt/c/Users/hrush/OneDrive/Desktop/LoRA/
├── .git/                                      # Existing local repo on branch `main` (local commits only; NO `git push` to `origin`)
├── .gitignore                                 # Ignores __pycache__, *.pyc, intermediate checkpoints, HF cache, .env
├── README.md                                  # Honest project writeup: method, config, results, failures, limitations
├── pyproject.toml                             # Project metadata, pinned dependencies, pytest config
├── lora-qwen3-banking77-what-we-are-building.md  # Original problem statement (untouched)
├── DATA/
│   ├── banking77-train.csv                    # Read-only raw train source (10,003 rows)
│   └── banking77-test.csv                     # Read-only SEALED test source (3,080 rows)
├── configs/
│   └── experiment.yaml                        # Central config: seeds, split sizes, prompt, LoRA/SFT hyperparams, decoding params
├── data_processed/                            # Generated in Phase 1 (train/val only; test never materialized into training artifacts)
│   ├── label_list.json                        # Canonical sorted 77 labels + label2id/id2label
│   ├── split_manifest.json                    # SHA-256 checksums of raw CSVs, stratified split indices, seed=42
│   ├── train_9000.jsonl                       # Prompt-completion & messages formatted training set (9,000 rows)
│   └── val_1003.jsonl                         # Prompt-completion & messages formatted validation set (1,003 rows)
├── src/
│   ├── __init__.py
│   ├── config.py                              # Typed config loader & path constants
│   ├── data/
│   │   ├── __init__.py
│   │   ├── prepare_data.py                    # Verifies CSVs vs PolyAI/banking77, creates 9000/1003 stratified split & manifest
│   │   └── formatting.py                      # Canonical system prompt, Qwen3 chat formatting (enable_thinking=False), label parser
│   ├── baselines/
│   │   ├── __init__.py
│   │   ├── tfidf_baseline.py                  # Fits TF-IDF + LogisticRegression on 9,000 train; evaluates val; saves joblib
│   │   └── zero_shot_eval.py                  # Evaluates frozen Qwen3-0.6B on val (and reusable scoring function for Phase 4)
│   ├── train/
│   │   ├── __init__.py
│   │   └── train_lora.py                      # TRL SFTTrainer LoRA training on 9,000 train, val evaluation/selection
│   ├── eval/
│   │   ├── __init__.py
│   │   ├── metrics.py                         # Exact-match accuracy, macro-F1, valid-label rate, confusion/failure extraction
│   │   └── evaluate_test.py                   # SINGLE-PASS sealed test evaluator (Base vs TF-IDF vs LoRA on 3,080 rows)
│   └── serve/
│       ├── __init__.py
│       ├── model_loader.py                    # Thread-safe/locked local inference wrapper for Qwen3-0.6B + LoRA adapter
│       ├── app.py                             # FastAPI backend (/health, /predict, /labels, GET / serving static UI)
│       └── static/
│           └── index.html                     # Tiny self-contained HTML/CSS/JS demo UI
├── artifacts/
│   ├── tfidf_logreg.joblib                    # Frozen TF-IDF + LogisticRegression fitted on 9,000 train
│   └── lora_adapter/                          # Final saved PEFT adapter weights + tokenizer config (~20-40 MB)
├── outputs/
│   ├── baselines_val.json                     # Pre-training baselines on 1,003 val (committed BEFORE Phase 3)
│   ├── training_history.json                  # Per-epoch train/val loss, val accuracy, VRAM & runtime stats
│   ├── final_test_results.json                # Single-pass sealed 3,080 test metrics + failure examples
│   └── test_eval.lock                         # Created on Phase 4 completion to prevent accidental re-runs on test set
└── tests/
    ├── test_data_integrity.py                 # Verifies 9000/1003/3080 counts, stratification, zero val/test leakage, CSV checksums
    ├── test_prompt_and_masking.py             # Verifies enable_thinking=False alignment & -100 masking on all prompt tokens
    ├── test_metrics_and_parsing.py            # Verifies label parsing, valid-label rate, canonical 77-label edge cases
    └── test_api_smoke.py                      # FastAPI TestClient tests (/health, /predict schema, validation errors)
```

---

## 3. Experimental Integrity Guardrails & Enforcement

| Guardrail | Policy Requirement | Concrete Technical Enforcement |
|---|---|---|
| **G1. Baselines Recorded Before Training** | Base Qwen3-0.6B zero-shot & TF-IDF baselines must be recorded before LoRA training begins | Phase 2 outputs `outputs/baselines_val.json` (on 1,003 val) and `artifacts/tfidf_logreg.joblib`, and **commits them to local git** before Phase 3 is permitted to run. Phase 3 (`train_lora.py`) asserts that `outputs/baselines_val.json` exists and matches the split manifest checksum. |
| **G2. Sealed 3,080 Test Set (Touched Once at End)** | `DATA/banking77-test.csv` is never used for training, prompt engineering, or checkpoint selection | **Two-stage protocol:** (1) All pre-training baselines, prompt checks, and LoRA checkpoint selection use **only `val_1003.jsonl`**. (2) `prepare_data.py`, `tfidf_baseline.py`, `zero_shot_eval.py`, and `train_lora.py` never open `DATA/banking77-test.csv` (verified by code inspection and unit test). (3) At the very end (Phase 4), `evaluate_test.py` runs **one unified evaluation pass** on `DATA/banking77-test.csv` across frozen Base Qwen3-0.6B, frozen TF-IDF, and the final LoRA adapter, then writes `outputs/test_eval.lock` and refuses subsequent runs unless explicitly overridden with `--force-re-eval`. |
| **G3. No Copied Third-Party Adapters** | Adapter must be trained locally from `Qwen/Qwen3-0.6B` base weights | `train_lora.py` initializes a fresh `LoraConfig` (`r=16`, `lora_alpha=32`) directly on `Qwen/Qwen3-0.6B`, logs trainable parameter count and training loss curve to `outputs/training_history.json`, and saves the locally trained adapter to `artifacts/lora_adapter/`. |
| **G4. Pure Generative Output Only** | No classification head (`AutoModelForSequenceClassification`) reported as LLM result | Both `zero_shot_eval.py`, `evaluate_test.py`, and `serve/app.py` load `Qwen3ForCausalLM` (`AutoModelForCausalLM`) and evaluate `model.generate(...)` decoded text against the 77 canonical intent strings. TF-IDF + Logistic Regression is explicitly labeled as a traditional linear baseline, never an LLM result. |

---

## 4. Step-by-Step Implementation Plan

### Phase 0: Environment & Local Git Setup
**Goal:** Provision a fast, reproducible CUDA 12.8+/13.0 Python 3.12 environment on Linux ext4 and configure local Git tracking on the existing repo.  
**File Ownership:** `.gitignore`, `pyproject.toml`, external venv `~/.venvs/lora-banking77` (not inside workspace).

1. **Create ext4 virtual environment & install dependencies:**
   - Use `uv venv ~/.venvs/lora-banking77 --python 3.12` (avoids OneDrive NTFS sync overhead and Python 3.14 wheel gaps).
   - Install PyTorch with Blackwell (`sm_120`) CUDA support:  
     `uv pip install --python ~/.venvs/lora-banking77/bin/python torch --index-url https://download.pytorch.org/whl/cu128` (or `cu130` if preferred; verify `sm_120` execution).
   - Install ML/serving stack: `transformers`, `peft`, `trl`, `datasets`, `accelerate`, `scikit-learn`, `pandas`, `pyyaml`, `joblib`, `fastapi`, `uvicorn`, `httpx`, `pytest`, `huggingface_hub`.
   - Set environment defaults (`HF_HOME=~/.cache/huggingface`, `TOKENIZERS_PARALLELISM=false`).
2. **Verify existing local Git repository & add ignore/project files:**
   - Verify the existing repo inside `/mnt/c/Users/hrush/OneDrive/Desktop/LoRA` (`git status`, branch `main` at `0f4dab4`); keep all commits local only (**strictly NO `git push` to `origin` / GitHub**).
   - Author `.gitignore` (excluding `__pycache__/`, `.pytest_cache/`, `artifacts/checkpoints/`, `outputs/tmp*`, `*.pyc`, `.venv/`).
   - Author `pyproject.toml` with package layout (`src`), dependency pins captured from `uv pip freeze`, and `pytest` config.
3. **Hardware & Model Smoke Verification:**
   - Verify `torch.cuda.is_available() == True`, device name `NVIDIA GeForce RTX 5060`, `torch.cuda.get_device_capability() == (12, 0)`, `torch.cuda.is_bf16_supported() == True`, and a small `bfloat16` matmul on GPU succeeds.
   - Cache `Qwen/Qwen3-0.6B` to `~/.cache/huggingface` and confirm it loads in `bfloat16` on `cuda` without error.

**Phase 0 Verification:** Automated Python one-liner confirming `sm_120` CUDA `bf16` execution + `Qwen/Qwen3-0.6B` tokenizer/model load + `git status` clean with zero tracked temp artifacts.

---

### Phase 1: Data Preparation, Verification & Splitting
**Goal:** Produce deterministic `9,000 / 1,003 / 3,080` splits and verify Qwen3 chat formatting with **assistant-only loss masking**.  
**File Ownership:** `configs/experiment.yaml`, `src/config.py`, `src/data/prepare_data.py`, `src/data/formatting.py`, `data_processed/*`, `tests/test_data_integrity.py`, `tests/test_prompt_and_masking.py`.

1. **Canonical Configuration (`configs/experiment.yaml`):**
   - `seed: 42`
   - `model_name: "Qwen/Qwen3-0.6B"`
   - `system_prompt`: Exact text from problem statement:  
     `"Classify the banking query into exactly one of these 77 intents. Reply with only the intent name."`
   - `splits`: `train: 9000`, `val: 1003`, `test: 3080` (sealed path `DATA/banking77-test.csv`).
2. **Dataset Verification & Stratified Split (`src/data/prepare_data.py`):**
   - Compute and record SHA-256 checksums of `DATA/banking77-train.csv` and `DATA/banking77-test.csv` in `data_processed/split_manifest.json` (read-only metadata check on test CSV only — row contents are NOT split, processed, or inspected by training/tuning).
   - Cross-check `DATA/banking77-train.csv` against Hugging Face `PolyAI/banking77` (train split labels/counts) to confirm exact provenance.
   - Perform `sklearn.model_selection.StratifiedShuffleSplit` (or `train_test_split(..., test_size=1003, stratify=category, random_state=42)`) on `DATA/banking77-train.csv` to create `9,000` train and `1,003` validation rows, preserving all 77 classes proportionally.
   - Extract canonical sorted 77-label list to `data_processed/label_list.json`.
3. **Qwen3 Chat Formatting & Assistant-Only Loss (`src/data/formatting.py`):**
   - **Prompt construction:** Apply `tokenizer.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": query}], tokenize=False, add_generation_prompt=True, enable_thinking=False)`.  
     This yields:
     ```text
     <|im_start|>system
     Classify the banking query into exactly one of these 77 intents. Reply with only the intent name.<|im_end|>
     <|im_start|>user
     {query}<|im_end|>
     <|im_start|>assistant
     <think>

     </think>

     ```
   - **Completion construction:** `f"{intent_label}{tokenizer.eos_token}"` (strictly `<|im_end|>` with no trailing `\n` after `<|im_end|>`). `tests/test_prompt_and_masking.py` must assert no double-EOS tokens appear in tokenized completions.
   - **Why `prompt` / `completion` columns:** TRL `SFTTrainer` natively masks all `prompt` tokens with `-100` when given `{"prompt": ..., "completion": ...}` datasets, bypassing Qwen3's lack of `{% generation %}` Jinja tags and guaranteeing **zero loss on system prompt, user query, or `<think>\n\n</think>\n\n` prefix tokens**.
   - **Output parsing (`parse_predicted_label`):** Strip any residual `<think>...</think>` block (defensive for base model), strip whitespace/backticks/quotes/trailing newlines, and check exact membership in the canonical 77-label set (`label_set`). If not an exact member, `is_valid_label = False`. (No fuzzy matching to inflate accuracy.)
   - **Max length check:** Compute tokenized length distribution on `train_9000` + `val_1003`. Expect max length < 140 tokens (max query is 79 words + ~45 prompt/template tokens), so `max_length = 256` covers 100% of examples with zero truncation.

**Phase 1 Verification:**
- Run `pytest tests/test_data_integrity.py tests/test_prompt_and_masking.py`:
  - Assert `len(train) == 9000`, `len(val) == 1003`, all 77 classes present in both, 0 index overlap between train and val, and checksum matches `DATA/banking77-test.csv`.
  - Assert via TRL's collator / dataset processor that in tokenized training batches, **every token in `prompt` (including `<think>\n\n</think>\n\n`) has `label == -100`**, and **only** the intent label tokens + `<|im_end|>` have `label != -100`.

---

### Phase 2: Pre-Training Baselines (Recorded & Committed Before Training)
**Goal:** Establish and commit honest pre-training baselines before any LoRA training runs, without touching the sealed 3,080 test set.  
**File Ownership:** `src/baselines/tfidf_baseline.py`, `src/baselines/zero_shot_eval.py`, `src/eval/metrics.py`, `artifacts/tfidf_logreg.joblib`, `outputs/baselines_val.json`, `tests/test_metrics_and_parsing.py`.

1. **TF-IDF + Logistic Regression (`src/baselines/tfidf_baseline.py`):**
   - Pipeline: `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)` + `LogisticRegression(max_iter=1000, C=5.0, random_state=42)` (or standard linear config validated strictly on `val_1003`).
   - Fit strictly on `train_9000` (`text` -> `category`).
   - Evaluate on `val_1003` (accuracy, macro-F1; valid-label rate = 100% by construction).
   - Save frozen pipeline to `artifacts/tfidf_logreg.joblib`.
2. **Base `Qwen3-0.6B` Zero-Shot Baseline (`src/baselines/zero_shot_eval.py`):**
   - Load `Qwen/Qwen3-0.6B` in `bfloat16` on `cuda` (`model.eval()`).
   - Format `val_1003` using the exact Phase 1 prompt (`enable_thinking=False`, `add_generation_prompt=True`).
   - Decoding config (locked here and reused identically in Phase 4): `do_sample=False` (greedy deterministic), `max_new_tokens=24`, `pad_token_id=tokenizer.pad_token_id`, `eos_token_id=tokenizer.eos_token_id`, left-padded batching (`batch_size=32` or `64`).
   - Compute on `val_1003`: exact-match accuracy, macro-F1 (over valid + invalid predictions), valid-label rate (`%` outputs exactly matching one of the 77 canonical labels), and sample failure modes (invented labels, explanations, label confusion).
3. **Commit Pre-Training Baseline Artifact:**
   - Write `outputs/baselines_val.json` containing timestamp, git commit/manifest hashes, decoding config, TF-IDF val metrics, and Base Qwen3-0.6B zero-shot val metrics.
   - `git add` & `git commit` Phase 1–2 code, `outputs/baselines_val.json`, and `artifacts/tfidf_logreg.joblib` **before** running Phase 3.

**Phase 2 Verification:**
- `pytest tests/test_metrics_and_parsing.py` passes.
- `outputs/baselines_val.json` exists, shows Base Qwen3-0.6B zero-shot accuracy < 20% (expected low baseline) and TF-IDF val accuracy ~80%+, and is committed to local git prior to Phase 3.

---

### Phase 3: LoRA Fine-Tuning on RTX 5060 (8GB VRAM)
**Goal:** Fine-tune `Qwen3-0.6B` on `train_9000` with PEFT + TRL `SFTTrainer`, fitting comfortably inside ~6.9 GB free VRAM and selecting the best checkpoint strictly on `val_1003`.  
**File Ownership:** `src/train/train_lora.py`, `artifacts/lora_adapter/*`, `outputs/training_history.json`.

1. **Precondition Gate:**
   - Script verifies `outputs/baselines_val.json` exists and matches `data_processed/split_manifest.json` before loading the model. Never reads `DATA/banking77-test.csv`.
2. **LoRA Configuration (`peft.LoraConfig`):**
   - `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`, `task_type="CAUSAL_LM"`
   - `target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`
   - Expected trainable parameters: **~10.1M (~1.6–1.7% of 0.6B base weights)**. Log exact trainable vs total parameter counts via `model.print_trainable_parameters()`.
3. **TRL `SFTConfig` & VRAM/Host-RAM Budget (RTX 5060 ~6,963 MiB Free; WSL2 7.6 GiB RAM):**
   - `output_dir="artifacts/checkpoints"` (matches `.gitignore`)
   - `bf16=True`, `fp16=False`
   - `num_train_epochs=3`
   - `learning_rate=2e-4`, `lr_scheduler_type="cosine"`, `warmup_ratio=0.05`, `weight_decay=0.01`, `max_grad_norm=1.0`
   - `per_device_train_batch_size=4`, `gradient_accumulation_steps=8` (effective batch size = 32 -> ~281 steps/epoch, ~844 total steps)
   - `per_device_eval_batch_size=4`, `prediction_loss_only=True` (prevents gathering `[1003, seq_len, 151936]` fp32 eval logits in VRAM/host RAM)
   - `max_length=256`, `packing=False`, `completion_only_loss=True`
   - `gradient_checkpointing=True`, `gradient_checkpointing_kwargs={"use_reentrant": False}`
   - `optim="adamw_torch"`
   - `eval_strategy="epoch"`, `save_strategy="epoch"`, `load_best_model_at_end=True`, `metric_for_best_model="eval_loss"`, `greater_is_better=False`, `save_total_limit=2`
   - `seed=42`, `report_to="none"`
   - **Estimated VRAM footprint:**
     - `Qwen3-0.6B` frozen `bf16` weights: ~1.2–1.5 GB
     - LoRA weights + AdamW states + grads: ~0.15 GB
     - `bf16` + fp32-loss logits (`[4, 256, 151936]`): ~0.62 GB
     - Checkpointed activations + CUDA workspace: ~0.7–1.0 GB
     - **Total peak VRAM: ~2.7–3.3 GB** (leaves >3.5 GB safety margin below the ~6.96 GB free ceiling).
4. **Validation Checkpoint & Generative Val Check:**
   - After training finishes (and `load_best_model_at_end=True` restores the lowest-val-loss epoch checkpoint), run generative evaluation on `val_1003` (same greedy decoding as Phase 2) to verify validation accuracy and valid-label rate before saving the final adapter.
   - Save final adapter weights + tokenizer to `artifacts/lora_adapter/` and log peak VRAM (`torch.cuda.max_memory_allocated()`), wall-clock runtime, trainable param count, per-epoch train/val loss, and final val accuracy/valid-label rate to `outputs/training_history.json`.

**Phase 3 Verification:**
- Peak VRAM < 6.5 GB (no OOM).
- Trainable parameters match ~10M (1–2% of model).
- `artifacts/lora_adapter/adapter_model.safetensors` and `adapter_config.json` exist and load cleanly onto `Qwen/Qwen3-0.6B`.
- `val_1003` generative accuracy shows large jump over Phase 2 base baseline (target band 55–70%) and high valid-label rate (>95%).

---

### Phase 4: Single Final Evaluation on Sealed 3,080 Test Set
**Goal:** Unseal `DATA/banking77-test.csv` **exactly once** to obtain final side-by-side numbers for Base Qwen3-0.6B, TF-IDF + Logistic Regression, and the trained LoRA adapter.  
**File Ownership:** `src/eval/evaluate_test.py`, `outputs/final_test_results.json`, `outputs/test_eval.lock`.

1. **Single-Run Guardrail:**
   - Check `outputs/test_eval.lock` at startup; abort immediately if present (unless `--force-re-eval` is explicitly passed for audit).
   - Verify SHA-256 of `DATA/banking77-test.csv` matches `data_processed/split_manifest.json` and verify `outputs/baselines_val.json` exists.
2. **Side-by-Side Evaluation on 3,080 Test Queries (Sequential Memory-Safe Lifecycle):**
   - **Model 1 — Base `Qwen3-0.6B` (Zero-Shot):** Load with `low_cpu_mem_usage=True` (`bfloat16`), run exact Phase 2 prompt (`enable_thinking=False`) and greedy decoding (`do_sample=False, max_new_tokens=24`). Immediately unload after inference (`del model; gc.collect(); torch.cuda.empty_cache()`) so host RAM (7.6 GiB) and VRAM stay safely bounded before loading Model 3.
   - **Model 2 — `TF-IDF + Logistic Regression`:** Loaded from frozen `artifacts/tfidf_logreg.joblib`.
   - **Model 3 — `Qwen3-0.6B + LoRA` (Trained Adapter):** Load fresh base `Qwen3-0.6B` (`low_cpu_mem_usage=True`, `bfloat16`) + `PeftModel.from_pretrained(..., "artifacts/lora_adapter")`, same prompt and greedy decoding.
3. **Computed Metrics & Diagnostic Artifacts (`outputs/final_test_results.json`):**
   - Per model: `accuracy`, `macro_f1` (computed across the 77 true classes with `zero_division=0`; invalid predictions treated as wrong via an `__INVALID__` sentinel in `y_pred` while averaging macro-F1 over `labels=CANONICAL_77_LABELS` so invalid predictions penalize precision/recall without distorting class count), `valid_label_rate`, and inference throughput/latency.
   - Top confused intent pairs (e.g., `card_arrival` vs `card_delivery_estimate`, `pending_transfer` vs `transfer_timing`) and 8–10 real failure examples from the test set (query, true label, base prediction, LoRA prediction) for the README.
   - Write `outputs/test_eval.lock` upon completion.

**Phase 4 Verification:**
- `outputs/final_test_results.json` and `outputs/test_eval.lock` created in one pass.
- Fine-tuned LoRA test accuracy is within the honest **55–70%** target band (well above <20% base zero-shot and 47.79% 1-epoch public reference), with high valid-label rate.

---

### Phase 5: Local FastAPI Inference Service + Tiny Web UI
**Goal:** Serve the locally trained `Qwen3-0.6B + LoRA` adapter on RTX 5060 via FastAPI with a clean single-page web demo.  
**File Ownership:** `src/serve/model_loader.py`, `src/serve/app.py`, `src/serve/static/index.html`, `tests/test_api_smoke.py`.

1. **Inference Wrapper (`src/serve/model_loader.py`):**
   - Loads `Qwen/Qwen3-0.6B` (`bfloat16`, `device_map="cuda"` or `"auto"`, `eval()`) + `artifacts/lora_adapter` once at FastAPI startup (`lifespan`), using an `asyncio.Lock` / thread lock around GPU `generate()` calls to prevent concurrent VRAM spikes.
   - Exposes `predict(query: str) -> dict` returning `{"query": ..., "intent": ..., "raw_output": ..., "is_valid_label": ..., "latency_ms": ...}` using exact Phase 1/4 prompt (`enable_thinking=False`, `do_sample=False`, `max_new_tokens=24`).
   - Supports dependency injection / mockable predictor interface so `tests/test_api_smoke.py` can test API schema and validation fast on CPU as well as run an optional live-GPU smoke test.
2. **FastAPI Endpoints (`src/serve/app.py`):**
   - `GET /` -> serves `src/serve/static/index.html`.
   - `GET /health` -> returns `{"status": "ok", "model": "Qwen/Qwen3-0.6B", "adapter_loaded": true, "device": ...}`.
   - `GET /labels` -> returns the 77 canonical Banking77 intent names.
   - `POST /predict` -> accepts `{"query": str}` (validated so `query.strip()` is non-empty and max length <= 1000 chars -> HTTP 422 on empty/whitespace-only/overlong input), returns predicted intent, `is_valid_label`, `raw_output`, and `latency_ms`.
3. **Tiny Web UI (`src/serve/static/index.html`):**
   - Minimal, zero-build HTML/CSS/JS page: text input, clickable sample banking queries, "Classify Intent" button, displays predicted intent badge, valid-label indicator, and latency in ms, plus an explicit notice of model scope/limitations (77 banking intents only).

**Phase 5 Verification:**
- `pytest tests/test_api_smoke.py` passes.
- Live `uvicorn src.serve.app:app --host 127.0.0.1 --port 8000` check: `/health` returns 200 and `POST /predict` with `"my card was lost"` returns `"lost_or_stolen_card"` (or valid Banking77 intent) with sub-second latency on RTX 5060.

---

### Phase 6: Honest README & Final Verification Suite
**Goal:** Document the project transparently in `README.md`, run the full local test suite, and create a clean local Git commit.  
**File Ownership:** `README.md`.

1. **`README.md` Contents (Grounded Directly in Artifacts):**
   - **Overview & Problem:** Why zero-shot Qwen3-0.6B fails (<20%) and why LoRA generative fine-tuning matters.
   - **Data & Integrity Protocol:** `9,000 / 1,003 / 3,080` split, sealed test rule, Qwen3 `enable_thinking=False` chat formatting, assistant-only loss masking, pre-training baseline commitment.
   - **Training Configuration:** Exact table (`Qwen/Qwen3-0.6B`, `r=16`, `alpha=32`, `dropout=0.05`, 7 target modules, trainable params, `lr=2e-4`, `bf16`, 3 epochs, effective batch 32, peak VRAM & runtime on RTX 5060).
   - **Honest Results Table:** Base `Qwen3-0.6B` vs `LoRA Qwen3-0.6B` vs `TF-IDF + Logistic Regression` on Accuracy, Macro-F1, and Valid-Label Rate (3,080 test set).
   - **Real Failure Examples:** Actual misclassified test queries from `outputs/final_test_results.json` (showing confusable intents).
   - **Explicit Limitations:** All 5 limitations from the problem statement (77 banking intents only; classifier not chatbot; ~1 in 3 wrong on confusable intents; tied to Qwen3-0.6B; short English queries only).
   - **Reproducible Local Commands:** Exact commands for setup, data prep, baselines, training, single test eval, FastAPI server, and `pytest`.
2. **Final Local Verification:**
   - Run full `pytest -v` across all unit/API tests.
   - Verify `git status` has no stray temp files or checkpoints, commit final deliverables locally on `main`, and verify **no remote push is performed** (`origin/main` remains unpushed; all work stays strictly local).

---

## 5. Verification & Milestone Summary Table

| Phase | Disjoint Primary Files Owned | Key Parameters / Invariants | Concrete Acceptance Check |
|---|---|---|---|
| **0. Env & Git** | `.gitignore`, `pyproject.toml`, `~/.venvs/lora-banking77` | Python 3.12, PyTorch `cu128`/`cu130` (`sm_120`), existing `main` repo (local commits only, no push) | `torch.cuda.is_bf16_supported() == True`, `Qwen/Qwen3-0.6B` loads in `bf16` on RTX 5060, `git status` on `main` |
| **1. Data & Formatting** | `configs/experiment.yaml`, `src/config.py`, `src/data/*`, `data_processed/*`, `tests/test_data_integrity.py`, `tests/test_prompt_and_masking.py` | 9,000 / 1,003 stratified split (`seed=42`); test CSV untouched; `enable_thinking=False`; completion `f"{intent_label}{tokenizer.eos_token}"`; prompt tokens masked `-100` | `pytest` confirms exact split sizes, 77 classes, checksum manifest, no double-EOS, and `-100` on all prompt+`<think>` tokens |
| **2. Pre-Training Baselines** | `src/baselines/*`, `src/eval/metrics.py`, `artifacts/tfidf_logreg.joblib`, `outputs/baselines_val.json`, `tests/test_metrics_and_parsing.py` | TF-IDF fit on 9,000; zero-shot greedy (`max_new_tokens=24`); evaluated on `val_1003` only | `outputs/baselines_val.json` committed to local git **before** Phase 3 starts; `pytest` passes |
| **3. LoRA Training** | `src/train/train_lora.py`, `artifacts/lora_adapter/*`, `outputs/training_history.json` | `r=16, alpha=32, dropout=0.05`, 7 modules, `lr=2e-4, bf16, 3 epochs`, eff. batch 32, `max_len=256`, `completion_only_loss=True`, `prediction_loss_only=True`, `per_device_eval_batch_size=4`, grad ckpt | Peak VRAM < 6.5 GB; ~10M trainable params; best val checkpoint saved; `val_1003` acc in target range |
| **4. Sealed Test Eval** | `src/eval/evaluate_test.py`, `outputs/final_test_results.json`, `outputs/test_eval.lock` | Single pass on 3,080 sealed test set comparing Base vs TF-IDF vs LoRA (`zero_division=0`; explicit unload between GPU models) | Lock file written; LoRA test accuracy 55–70%, high valid-label rate, failures & macro-F1 recorded |
| **5. FastAPI + Web UI** | `src/serve/*`, `tests/test_api_smoke.py` | Local `Qwen3-0.6B + LoRA` (`bf16`), GPU lock, `/health`, `/predict` (`query.strip()` non-empty), `/labels`, `/` | `pytest tests/test_api_smoke.py` passes + live `/predict` query returns valid Banking77 intent |
| **6. README & QA** | `README.md` | Honest numbers, failure examples, all 5 limitations, reproducible local cmds | Full `pytest -v` green; local commit on `main` only (no remote push) |
