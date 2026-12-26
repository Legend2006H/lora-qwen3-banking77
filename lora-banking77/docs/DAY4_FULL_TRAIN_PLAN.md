# Day 4 Implementation Plan: Full LoRA Training (`src/train.py`)

> Historical design notes. For current results, commands and release behavior, see the [project README](../../README.md).


> **Purpose:** Run the full 3-epoch LoRA fine-tuning of `Qwen/Qwen3-0.6B` on all `9,000` training examples (`data/train.jsonl`) with per-epoch validation on `1,003` examples (`data/val.jsonl`) using TRL `SFTTrainer`, selecting the best checkpoint by `eval_loss` and saving the final adapter to `outputs/adapter/`.
> **Rule:** Never train, tune, or inspect `data/test.jsonl` (`3,080` rows) during Day 4. `outputs/results.json` (from Day 2 `src/baseline.py`) must already exist, Day 3 `--smoke` (`src/train.py --smoke`) must have passed, and per `AGENTS.md`, obtain explicit user approval before launching the full GPU training run.

---

## 1. Prerequisites & Current Workspace State

Before running Day 4 steps, confirm Days 0–3 are complete:
- **Virtual environment (Linux ext4):** `~/.venvs/lora-banking77` (Python `3.12.16`) with `torch==2.11.0+cu128`, `transformers`, `peft`, `trl`, `datasets`, `accelerate`, `scikit-learn`, `fastapi`, `uvicorn`, `pytest`, `httpx`.
- **Environment variables (avoid OneDrive `/mnt/c` I/O churn):**
  ```bash
  export HF_HOME="$HOME/.cache/huggingface"
  export TOKENIZERS_PARALLELISM=false
  ```
- **Hardware target:** NVIDIA GeForce RTX 5060 (`sm_120`, 8 GB VRAM) with `torch.cuda.is_bf16_supported() == True`.
- **Observed codebase & artifact state in `lora-banking77/`:**
  - `src/utils.py` (`50` lines) and `src/train.py` (`156` lines) are implemented.
  - `data/` contains `labels.json` (`77` intents), `train.jsonl` (`9,000` rows), `val.jsonl` (`1,003` rows), and sealed `test.jsonl` (`3,080` rows).
  - `outputs/results.json` (created by Day 2 `src/baseline.py` with `baselines_val`) must exist before `src/train.py` will run.
  - Day 3 `python src/train.py --smoke` (`2,000` train / `250` val, `1` epoch) must have completed without CUDA OOM and confirmed downward training loss.
  - Offline CPU unit tests live in `../tests/test_train.py`.

---

## 2. Detailed Design: `lora-banking77/src/train.py`

### 2.1 Anchored Paths & Pre-Training Baseline Gate
`src/train.py` imports `DATA_DIR`, `MODEL_NAME`, and `OUTPUTS_DIR` from `src.utils` (or `utils` when invoked from inside `lora-banking77/`) and defines:
```python
ADAPTER_DIR = OUTPUTS_DIR / "adapter"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
```
- **Baseline integrity gate:** Before loading datasets or model weights, `main()` checks:
  ```python
  if not (OUTPUTS_DIR / "results.json").exists():
      raise FileNotFoundError(
          "outputs/results.json not found. Run `python src/baseline.py` first "
          "so pre-training baselines are recorded before training."
      )
  ```
- **Why:** Enforces the experimental integrity rule that TF-IDF + Logistic Regression and zero-shot Base `Qwen3-0.6B` baselines are locked in `outputs/results.json` *before* any fine-tuning begins.

### 2.2 CLI & Full-Mode Dataset Sizing (`--smoke` vs. Full)
- `parse_args()` exposes a single flag: `--smoke` (`action="store_true"`).
- When `--smoke` is **omitted** (Day 4 full run):
  - `train_ds`: all `9,000` rows from `data/train.jsonl`
  - `val_ds`: all `1,003` rows from `data/val.jsonl`
  - `epochs = 3`
  - Prints: `Running FULL mode: 9000 train / 1003 val, 3 epochs.`
- **Optimizer step math (full mode):**
  - `per_device_train_batch_size = 4` and `gradient_accumulation_steps = 4` give an effective batch size of `16`.
  - `9,000 / 16 = 562.5` batches (`563` optimizer steps per epoch, `~1,689` total steps over `3` epochs).
  - With `logging_steps = 25`, training loss is logged roughly every `25` optimizer steps (`~22` logs per epoch).
- **Assistant-only `-100` loss masking:** Because `train.jsonl` and `val.jsonl` provide separate `"prompt"` and `"completion"` columns (`"{label}<|im_end|>"`), TRL `SFTTrainer` automatically enables `completion_only_loss=True` and masks all prompt tokens (including `<|im_start|>system...`, user query, and `<think>\n\n</think>\n\n`) with `-100`.

### 2.3 Base Model, Tokenizer & KV-Cache Setup
```python
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model.config.use_cache = False
```
- `MODEL_NAME = "Qwen/Qwen3-0.6B"` (~1.2 GB in `torch.bfloat16`).
- `tokenizer.pad_token = tokenizer.eos_token` (`<|im_end|>`) avoids resizing the embedding matrix and matches `prepare_data.py`, `baseline.py`, `evaluate.py`, and `app.py`.
- `model.config.use_cache = False` disables KV-caching during training because KV-cache is incompatible with `gradient_checkpointing=True`.

### 2.4 Locked LoRA Configuration (`LoraConfig`)
```python
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)
```
- **Why all 7 linear layers:** Adapts both attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and MLP projections (`gate_proj`, `up_proj`, `down_proj`), yielding ~10M trainable parameters (~1–2% of total `Qwen3-0.6B` parameters).
- **Scaling:** `lora_alpha=32` with `r=16` sets the LoRA update scale `lora_alpha / r = 2.0`, with `lora_dropout=0.05` for light regularization across 3 epochs.

### 2.5 Locked `SFTConfig` Hyperparameters & VRAM/OOM Safeguards
`src/train.py` uses a signature check for warmup compatibility across `transformers` versions:
```python
sft_params = inspect.signature(SFTConfig.__init__).parameters
warmup_kwarg = {"warmup_ratio": 0.03} if "warmup_ratio" in sft_params else {"warmup_steps": 0.03}
```
(`transformers >= 5.x` replaced `warmup_ratio` with float `warmup_steps`, where `0.03` means 3% warmup.)

| Parameter | Locked Value | Purpose / 8 GB VRAM Safeguard |
|---|---|---|
| `output_dir` | `str(CHECKPOINTS_DIR)` (`outputs/checkpoints`) | Stores epoch checkpoints |
| `num_train_epochs` | `3` | Full training schedule (vs. `1` in `--smoke`) |
| `learning_rate` | `2e-4` | Standard LoRA LR for `0.6B` causal LM |
| `lr_scheduler_type` | `"cosine"` | Smooth cosine decay after `3%` warmup |
| `per_device_train_batch_size` | `4` | Keeps activation memory small on 8 GB VRAM |
| `gradient_accumulation_steps` | `4` | Achieves effective batch size `16` without extra VRAM |
| `per_device_eval_batch_size` | `4` | Matches train micro-batch for safe epoch eval |
| `prediction_loss_only` | `True` | Avoids storing full `[1003, seq_len, 151936]` eval logits in RAM/VRAM |
| `max_length` | `256` | Fits all Banking77 `prompt + completion` rows (`max <= 141` tokens) with `0` truncation |
| `bf16` | `True` | Native RTX 5060 precision; halves weight memory vs. `fp32` without `fp16` `GradScaler` |
| `gradient_checkpointing` | `True` | Recomputes forward activations on backward pass to stay well under 8 GB VRAM |
| `gradient_checkpointing_kwargs` | `{"use_reentrant": False}` | Modern PyTorch non-reentrant checkpointing compatible with LoRA |
| `optim` | `"adamw_torch_fused"` | Fused CUDA AdamW kernel for speed and lower overhead |
| `eval_strategy` | `"epoch"` | Computes `eval_loss` on `val.jsonl` (`1,003` rows) at the end of epochs 1, 2, 3 |
| `save_strategy` | `"epoch"` | Saves checkpoint at the end of each epoch |
| `load_best_model_at_end` | `True` | Reloads the checkpoint with lowest `eval_loss` (`greater_is_better=False`) |
| `save_total_limit` | `2` | Caps disk usage in `outputs/checkpoints/` to at most 2 checkpoints |
| `logging_steps` | `25` | Logs training loss every 25 optimizer steps |
| `seed` | `42` | Reproducibility |
| `report_to` | `"none"` | Offline/local logging only |

### 2.6 Adapter Saving & Peak VRAM Reporting
After `trainer.train()` finishes (and `load_best_model_at_end=True` restores the best epoch checkpoint):
```python
ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
trainer.model.save_pretrained(str(ADAPTER_DIR))
tokenizer.save_pretrained(str(ADAPTER_DIR))

peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
print(f"Saved LoRA adapter to {ADAPTER_DIR}. Peak VRAM: {peak_vram_gb:.2f} GB")
```
- **Artifacts written to `outputs/adapter/`:** `adapter_model.safetensors`, `adapter_config.json`, and tokenizer files (`tokenizer.json`, `tokenizer_config.json`, etc.).
- Both `outputs/adapter/` and `outputs/checkpoints/` are gitignored in `lora-banking77/.gitignore`.

### 2.7 Edge Cases & Failure Modes
1. **Missing `outputs/results.json`:** `train.py` raises `FileNotFoundError` immediately before downloading or allocating GPU memory.
2. **Prior `--smoke` artifacts:** Running full `src/train.py` overwrites `outputs/adapter/` with the new best 3-epoch adapter and rotates `outputs/checkpoints/` (`save_total_limit=2`). If you want clean checkpoint numbering before Day 4, you may remove `outputs/checkpoints/` prior to starting, though it is not required.
3. **VRAM contention / OOM:** Close other GPU-consuming desktop applications before running. Do **not** alter locked `per_device_train_batch_size=4`, `max_length=256`, or `gradient_checkpointing=True` without explicit user approval (`AGENTS.md`).
4. **Sealed test discipline:** `src/train.py` never references `data/test.jsonl`.

---

## 3. Step-by-Step Day 4 Execution Runbook

### Step 4.1 — Pre-Flight CPU Unit Tests & CLI Check
Verify `src/train.py` passes all mocked CPU tests (baseline gate + locked LoRA/`SFTConfig` hyperparameters) and compiles cleanly:
```bash
cd <repository>
CUDA_VISIBLE_DEVICES="" ~/.venvs/lora-banking77/bin/pytest -v tests/test_train.py
~/.venvs/lora-banking77/bin/python -m py_compile lora-banking77/src/train.py
~/.venvs/lora-banking77/bin/python lora-banking77/src/train.py --help >/dev/null
```
**Expected outcome:** Both tests in `tests/test_train.py` pass (`test_train_enforces_results_json_gate` and `test_train_locked_lora_and_sft_config` parametrized for `--smoke` and full mode).

---

### Step 4.2 — Pre-Run Artifact & GPU Gate Check
Confirm `outputs/results.json` contains `baselines_val`, `data/train.jsonl` and `data/val.jsonl` have exact expected row counts, and the GPU is available with `bf16` support:
```bash
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
cd <repository>/lora-banking77

~/.venvs/lora-banking77/bin/python -c "
import json, torch
from pathlib import Path
import sys
sys.path.insert(0, 'src')
from utils import DATA_DIR, OUTPUTS_DIR, load_jsonl

res = json.loads((OUTPUTS_DIR / 'results.json').read_text(encoding='utf-8'))
assert 'baselines_val' in res, 'Missing baselines_val in outputs/results.json'
assert len(load_jsonl(DATA_DIR / 'train.jsonl')) == 9000
assert len(load_jsonl(DATA_DIR / 'val.jsonl')) == 1003
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
free_gb, total_gb = (x / (1024**3) for x in torch.cuda.mem_get_info())
print(f'Pre-flight OK: baselines present, 9000/1003 splits, GPU {torch.cuda.get_device_name(0)} ({free_gb:.2f}/{total_gb:.2f} GB free)')
"
```

---

### Step 4.3 — Run Full 3-Epoch LoRA Training
*(Requires explicit user approval per `AGENTS.md` before executing on GPU.)*
```bash
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
cd <repository>/lora-banking77

~/.venvs/lora-banking77/bin/python src/train.py
```
**What to monitor during the run:**
- Startup prints: `Running FULL mode: 9000 train / 1003 val, 3 epochs.`
- `print_trainable_parameters()` reports ~10M trainable parameters (~1–2% of total).
- Training `loss` trends downward across `logging_steps=25`.
- At the end of each of the 3 epochs, `eval_loss` is logged on `val.jsonl` (`1,003` rows).
- Final line prints: `Saved LoRA adapter to .../outputs/adapter. Peak VRAM: <X.XX> GB` with Peak VRAM `< 8.00` GB.

---

### Step 4.4 — Post-Run Adapter & Sealed Test Verification
Verify the saved adapter config matches the locked LoRA settings, `outputs/checkpoints/` respects `save_total_limit=2`, and `data/test.jsonl` remains untouched:
```bash
CUDA_VISIBLE_DEVICES="" ~/.venvs/lora-banking77/bin/python -c "
import json
import sys
sys.path.insert(0, '<repository>/lora-banking77/src')
from utils import DATA_DIR, OUTPUTS_DIR

adapter_dir = OUTPUTS_DIR / 'adapter'
assert (adapter_dir / 'adapter_model.safetensors').exists(), 'Missing adapter_model.safetensors'
cfg = json.loads((adapter_dir / 'adapter_config.json').read_text(encoding='utf-8'))
assert cfg['r'] == 16 and cfg['lora_alpha'] == 32
assert abs(cfg['lora_dropout'] - 0.05) < 1e-6
assert set(cfg['target_modules']) == {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'}

ckpts = list((OUTPUTS_DIR / 'checkpoints').glob('checkpoint-*'))
assert 1 <= len(ckpts) <= 2, f'Expected 1-2 checkpoints, found {len(ckpts)}'
assert (DATA_DIR / 'test.jsonl').exists()
print(f'Day 4 adapter OK: r={cfg[\"r\"]}, alpha={cfg[\"lora_alpha\"]}, checkpoints={len(ckpts)}')
"
```

---

## 4. Day 4 Gate Check Summary Table

| Gate | Runs On | What It Proves | Blocking? |
|---|---|---|---|
| **G4.1 Pre-Flight CPU Tests** | CPU | `tests/test_train.py` passes (baseline gate + locked LoRA/`SFTConfig` checks) | Yes |
| **G4.2 Baseline & Data Gate** | CPU/GPU | `outputs/results.json` (`baselines_val`) exists, `9,000/1,003` splits intact, `bf16` GPU ready | Yes |
| **G4.3 Full 3-Epoch Training** | GPU | `python src/train.py` completes 3 epochs without OOM; peak VRAM `< 8.0` GB; `eval_loss` logged per epoch | Yes |
| **G4.4 Adapter Persistence** | CPU | `outputs/adapter/adapter_model.safetensors` and `adapter_config.json` match locked `r=16, alpha=32` config | Yes |
| **G4.5 Sealed Test Discipline** | Process | `data/test.jsonl` (`3,080` rows) was never read or touched during Day 4 | Yes |

---

## 5. Day 4 Explain-Back Questions (Answer Before Moving to Day 5)

1. **What does `gradient_accumulation_steps=4` with `per_device_train_batch_size=4` achieve?**
   - It processes 4 examples per forward/backward micro-batch—keeping activation memory inside 8 GB VRAM—and accumulates gradients over 4 micro-batches before stepping AdamW, achieving the gradient stability of an effective batch size of `16` (`4 × 4`).
2. **Why do we use `gradient_checkpointing=True` (with `model.config.use_cache = False`) and `prediction_loss_only=True`, and what is the trade-off?**
   - `gradient_checkpointing=True` discards intermediate forward activations and recomputes them during backpropagation, cutting peak VRAM significantly at the cost of ~20–30% slower step time (requiring `use_cache=False`). `prediction_loss_only=True` avoids accumulating full `151,936`-vocab eval logits in memory during epoch validation.
3. **Why do we set `load_best_model_at_end=True` with `metric_for_best_model="eval_loss"` and `greater_is_better=False`?**
   - If the model begins to overfit in epoch 3, `SFTTrainer` automatically restores the epoch checkpoint with the lowest validation loss (`eval_loss`) before saving `outputs/adapter/`.
