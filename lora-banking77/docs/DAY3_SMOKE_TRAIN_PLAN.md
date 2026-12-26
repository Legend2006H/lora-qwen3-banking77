# Day 3 Implementation Plan: LoRA Smoke Run (`src/train.py --smoke`)

> Historical design notes. For current results, commands and release behavior, see the [project README](../../README.md).


> **Purpose:** Run a fast 1-epoch LoRA smoke test on `2,000` training examples and `250` validation examples (`python src/train.py --smoke`) to verify zero CUDA OOMs on 8GB VRAM, downward training loss, `~1–2%` trainable parameters, and clean adapter + tokenizer saving to `outputs/adapter/`.
> **Rule:** `outputs/results.json` (Day 2 baselines) must exist before `src/train.py` runs, and `data/test.jsonl` (3,080 rows) must remain completely untouched.

---

## 1. Prerequisites & Current Workspace State

Before running Day 3 steps, confirm Days 0–2 are complete:
- **Virtual environment (Linux ext4):** `~/.venvs/lora-banking77` (Python `3.12.16`) with `torch`, `transformers`, `peft`, `trl`, `datasets`, `accelerate`, `scikit-learn`, `fastapi`, `uvicorn`, `pytest`, `httpx`.
- **Environment variables (avoid OneDrive `/mnt/c` I/O churn):**
  ```bash
  export HF_HOME="$HOME/.cache/huggingface"
  export TOKENIZERS_PARALLELISM=false
  ```
- **Observed workspace state in `lora-banking77/`:**
  - `src/train.py` (156 lines) is implemented; CPU unit tests live in `../tests/test_train.py`.
  - Day 1 splits exist in `data/`: `labels.json` (`77`), `train.jsonl` (`9,000`), `val.jsonl` (`1,003`), `test.jsonl` (`3,080`, sealed).
  - Day 2 baselines exist in `outputs/results.json` (`baselines_val`).
  - `outputs/adapter/` and `outputs/checkpoints/` do not exist yet.

---

## 2. Detailed Design: `lora-banking77/src/train.py` (`--smoke` Mode)

### 2.1 Paths & CLI (`parse_args()`)
- Anchored output paths from `src/utils.py`:
  - `ADAPTER_DIR = OUTPUTS_DIR / "adapter"`
  - `CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"`
- `parse_args()` exposes `--smoke` (`action="store_true"`):
  - When `--smoke` is passed:
    - `train_ds = train_ds.select(range(min(2000, len(train_ds))))` (`2,000` rows)
    - `val_ds = val_ds.select(range(min(250, len(val_ds))))` (`250` rows)
    - `epochs = 1`
  - When `--smoke` is omitted (Day 4 full run): uses all `9,000` train / `1,003` val rows for `3` epochs.

### 2.2 Pre-Training Integrity Gate
At the start of `main()`:
```python
if not (OUTPUTS_DIR / "results.json").exists():
    raise FileNotFoundError(
        "outputs/results.json not found. Run `python src/baseline.py` first "
        "so pre-training baselines are recorded before training."
    )
```
This guarantees Day 2 baselines are recorded before any fine-tuning begins.

### 2.3 Dataset Loading & Assistant-Only Loss Masking
```python
dataset = load_dataset(
    "json",
    data_files={
        "train": str(DATA_DIR / "train.jsonl"),
        "validation": str(DATA_DIR / "val.jsonl"),
    },
)
```
Because `train.jsonl` and `val.jsonl` provide `prompt` and `completion` columns, TRL `SFTTrainer` automatically enables `completion_only_loss=True`, masking all `prompt` tokens (system prompt, user query, and `<think>\n\n</think>\n\n`) with `-100` and computing loss solely on `{label}<|im_end|>`.

### 2.4 Base Model & Tokenizer Setup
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
- `tokenizer.pad_token = tokenizer.eos_token` matches `prepare_data.py` without resizing embeddings.
- `model.config.use_cache = False` is required because KV-caching is incompatible with `gradient_checkpointing=True` during training.

### 2.5 Locked LoRA Configuration (`LoraConfig`)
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
Adapts all 7 attention and MLP linear projections (`~10M` trainable parameters, `~1–2%` of `Qwen/Qwen3-0.6B`), keeping base weights frozen in `bf16`.

### 2.6 Locked Training Hyperparameters (`SFTConfig`)
`src/train.py` adapts the warmup argument dynamically for `transformers >= 5.x` compatibility:
```python
sft_params = inspect.signature(SFTConfig.__init__).parameters
warmup_kwarg = {"warmup_ratio": 0.03} if "warmup_ratio" in sft_params else {"warmup_steps": 0.03}
```
Full `SFTConfig` settings used in `--smoke`:
- `output_dir = str(CHECKPOINTS_DIR)`
- `num_train_epochs = 1` (`epochs`)
- `learning_rate = 2e-4`, `lr_scheduler_type = "cosine"`, `**warmup_kwarg` (`3%` warmup)
- `per_device_train_batch_size = 4`, `gradient_accumulation_steps = 4` (effective batch size = `16`; `2,000 / 16 = 125` optimizer steps in 1 smoke epoch)
- `per_device_eval_batch_size = 4`, `prediction_loss_only = True` (avoids storing full eval logits in VRAM/RAM)
- `max_length = 256`, `bf16 = True`
- `gradient_checkpointing = True`, `gradient_checkpointing_kwargs = {"use_reentrant": False}`
- `optim = "adamw_torch_fused"`
- `eval_strategy = "epoch"`, `save_strategy = "epoch"`, `load_best_model_at_end = True`, `metric_for_best_model = "eval_loss"`, `greater_is_better = False`, `save_total_limit = 2`
- `logging_steps = 25`, `seed = 42`, `report_to = "none"`

### 2.7 Training, Saving & Peak VRAM Reporting
```python
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=tokenizer,
    peft_config=lora_config,
)
trainer.model.print_trainable_parameters()
trainer.train()

ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
trainer.model.save_pretrained(str(ADAPTER_DIR))
tokenizer.save_pretrained(str(ADAPTER_DIR))

peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
print(f"Saved LoRA adapter to {ADAPTER_DIR}. Peak VRAM: {peak_vram_gb:.2f} GB")
```

### 2.8 Edge Cases, Failure Modes & Downstream Contracts
1. **Error paths & guards:**
   - **Missing `outputs/results.json`:** Raises `FileNotFoundError` immediately before loading datasets or model weights.
   - **CUDA OOM during eval:** Prevented by `per_device_eval_batch_size=4` and `prediction_loss_only=True`.
   - **Gradient checkpointing + KV-cache conflict:** Prevented by `model.config.use_cache = False` and `gradient_checkpointing_kwargs={"use_reentrant": False}`.
   - **`warmup_ratio` removal in `transformers >= 5.x`:** Handled by `inspect.signature(SFTConfig.__init__).parameters` fallback to `warmup_steps=0.03`.
2. **Smoke artifact lifecycle & downstream contracts:**
   - Day 3 `--smoke` writes a 1-epoch adapter to `outputs/adapter/` and checkpoint files to `outputs/checkpoints/`.
   - **Do NOT run `src/evaluate.py` on the Day 3 smoke adapter**—`data/test.jsonl` is sealed until after Day 4 full 3-epoch training (`python src/train.py`), which overwrites `outputs/adapter/` with the best-val-loss full adapter.

---

## 3. Step-by-Step Day 3 Execution Runbook

### Step 3.1 — Pre-Flight CPU Unit Tests (Mocked, Zero GPU/Disk Writes)
Run the `train.py` unit tests (baseline gate + locked LoRA/SFT hyperparameters) and check `--help`:
```bash
cd <repository>
CUDA_VISIBLE_DEVICES="" ~/.venvs/lora-banking77/bin/pytest -v tests/test_train.py
~/.venvs/lora-banking77/bin/python lora-banking77/src/train.py --help
```
**Expected outcome:** Both `test_train_enforces_results_json_gate` and `test_train_locked_lora_and_sft_config` (`--smoke` and full) pass on CPU.

---

### Step 3.2 — Run Smoke Training (`src/train.py --smoke`)
Run 1-epoch LoRA training on `2,000` train / `250` val examples from `lora-banking77/`:
```bash
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
cd <repository>/lora-banking77

~/.venvs/lora-banking77/bin/python src/train.py --smoke
```
**Expected stdout & behavior:**
- `Running SMOKE mode: 2000 train / 250 val, 1 epoch.`
- `trainable params:` printout showing `~1–2%` trainable parameters (`~10M`).
- Training loss logged every `25` steps (across `125` total steps), trending downward, followed by epoch `eval_loss`.
- `Saved LoRA adapter to .../lora-banking77/outputs/adapter. Peak VRAM: <8.00 GB`.

---

### Step 3.3 — Post-Run Smoke Verification & Gate Check
Verify the adapter files, LoRA config values, checkpoints directory, and that `outputs/results.json` still contains only `baselines_val`:
```bash
CUDA_VISIBLE_DEVICES="" ~/.venvs/lora-banking77/bin/python -c "
import json, sys
sys.path.insert(0, '<repository>/lora-banking77/src')
from utils import OUTPUTS_DIR

adapter_dir = OUTPUTS_DIR / 'adapter'
assert (adapter_dir / 'adapter_model.safetensors').exists(), 'Missing adapter_model.safetensors'
assert (adapter_dir / 'adapter_config.json').exists(), 'Missing adapter_config.json'
assert (adapter_dir / 'tokenizer_config.json').exists(), 'Missing tokenizer_config.json'
assert (OUTPUTS_DIR / 'checkpoints').exists(), 'Missing checkpoints dir'

cfg = json.loads((adapter_dir / 'adapter_config.json').read_text(encoding='utf-8'))
assert cfg['r'] == 16 and cfg['lora_alpha'] == 32
assert set(cfg['target_modules']) == {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'}

res = json.loads((OUTPUTS_DIR / 'results.json').read_text(encoding='utf-8'))
assert 'baselines_val' in res and 'final_test' not in res

print('Day 3 smoke verification OK:', sorted(p.name for p in adapter_dir.iterdir()))
"
```

---

## 4. Day 3 Gate Check Summary Table

| Gate | Runs On | What It Proves | Blocking? |
|---|---|---|---|
| **G3.1 Pre-Flight CPU Tests** | CPU | `results.json` gate and locked `LoraConfig`/`SFTConfig` (`--smoke` = 1 epoch) pass in `tests/test_train.py` | Yes |
| **G3.2 No OOM on 8GB VRAM** | GPU | `src/train.py --smoke` completes 1 epoch (`2,000` train / `250` val) with Peak VRAM `< 8.00 GB` | Yes |
| **G3.3 Loss & Parameter Sanity** | GPU | Trainable parameters are `~1–2%` (`~10M`), and logged training loss trends downward | Yes |
| **G3.4 Adapter Artifacts Saved** | CPU | `outputs/adapter/` contains `adapter_model.safetensors`, `adapter_config.json`, and tokenizer files | Yes |
| **G3.5 Sealed Test Discipline** | Process | `data/test.jsonl` untouched; `src/evaluate.py` is **not** run on the smoke adapter | Yes |

---

## 5. Day 3 Explain-Back Questions (Answer Before Moving to Day 4)

1. **What do `r=16` and `lora_alpha=32` control?**
   - `r=16` is the rank of the low-rank decomposition matrices (`B * A`) added alongside frozen linear weights, controlling adapter capacity and trainable parameter count. `lora_alpha=32` scales the LoRA update by `lora_alpha / r = 2.0`, controlling the effective magnitude of adapter updates relative to the base weights.
2. **Why do we target all 7 linear layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) instead of just `q_proj` and `v_proj`?**
   - Adapting both attention projections (`q, k, v, o`) and MLP projections (`gate, up, down`) gives the 0.6B model capacity to adjust both how it attends to banking query tokens and how it maps features to the 77 intent names, while still keeping trainable parameters around `~1–2%` (`~10M`).
3. **Why does `src/train.py` set `model.config.use_cache = False` and `prediction_loss_only=True`?**
   - KV-caching (`use_cache=True`) is incompatible with `gradient_checkpointing=True` because intermediate activations are recomputed during backpropagation. `prediction_loss_only=True` prevents Hugging Face `Trainer` from retaining full vocabulary logits (`151,936` dims) across validation batches, avoiding VRAM/RAM spikes during epoch evaluation.
