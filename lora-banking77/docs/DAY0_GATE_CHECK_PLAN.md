# Day 0 Implementation Plan: Environment & CPU Test Gate Check (Before Any Training)

> Historical design notes. For current results, commands and release behavior, see the [project README](../../README.md).


> **Purpose:** Verify your Python environment, CUDA/GPU `bf16` readiness, Hugging Face access, and CPU-side logic **before** preparing data (Day 1), running baselines (Day 2), or running `--smoke` training (Day 3).
> **Rule:** Zero training runs and zero sealed test evaluations happen in Day 0.

---

## 1. Current State Observed on Your Machine
- **Virtual environment:** `~/.venvs/lora-banking77` (Python `3.12.16`) is created.
- **PyTorch CUDA:** `torch==2.11.0+cu128` (and CUDA 12.8 runtime libraries) is installed in `~/.venvs/lora-banking77`.
- **Remaining packages:** `transformers`, `peft`, `trl`, `datasets`, `accelerate`, `scikit-learn`, `fastapi`, `uvicorn` (from `lora-banking77/requirements.txt`) plus `pytest` and `httpx` (for CPU tests) still need to be installed into `~/.venvs/lora-banking77`.
- **Project files:** All 16 docs and code skeletons exist in `lora-banking77/`.

---

## 2. Step-by-Step Day 0 Execution Plan

### Step 0.1 — Install Remaining Dependencies (Keep `torch==2.11.0+cu128`)
Install the ML, baseline, serving, and test packages into `~/.venvs/lora-banking77` without overwriting CUDA PyTorch:

```bash
cd <repository>/lora-banking77
uv pip install --python ~/.venvs/lora-banking77/bin/python \
  transformers peft trl datasets accelerate scikit-learn fastapi uvicorn pytest httpx
```

**Expected outcome:** All packages resolve cleanly on Python 3.12 while keeping `torch==2.11.0+cu128`.

---

### Step 0.2 — Set Linux ext4 Cache Defaults
Keep Hugging Face downloads on Linux ext4 (`~/.cache/huggingface`) rather than `/mnt/c` (OneDrive NTFS) to avoid slow cross-filesystem I/O and OneDrive sync churn:

```bash
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
```

---

### Step 0.3 — GPU & `bf16` Hardware Gate Check (Quick 2-Second Probe)
Verify PyTorch sees the RTX 5060 (`sm_120`) and can execute `bfloat16` operations:

```bash
~/.venvs/lora-banking77/bin/python -c "
import torch
assert torch.cuda.is_available(), 'CUDA not available'
print('Device:', torch.cuda.get_device_name(0))
print('Capability:', torch.cuda.get_device_capability(0))
print('bf16 supported:', torch.cuda.is_bf16_supported())
x = torch.randn(64, 64, device='cuda', dtype=torch.bfloat16)
y = x @ x.T
print('bf16 matmul ok:', y.shape, y.dtype)
"
```

**Pass criteria:**
- `torch.cuda.is_available() == True`
- Device is `NVIDIA GeForce RTX 5060`
- `bf16 supported: True`
- `bf16 matmul ok: torch.Size([64, 64]) torch.bfloat16`

---

### Step 0.4 — CPU-Only Gate Checks (No GPU Training)

1. **Package Import Gate (CPU):**
   Verify every library in `requirements.txt` imports cleanly:
   ```bash
   ~/.venvs/lora-banking77/bin/python -c "
   import torch, transformers, peft, trl, datasets, accelerate, sklearn, fastapi, uvicorn
   print('All core imports OK')
   print('versions:', {
       'torch': torch.__version__,
       'transformers': transformers.__version__,
       'peft': peft.__version__,
       'trl': trl.__version__,
       'datasets': datasets.__version__,
   })
   "
   ```

2. **Qwen3 Tokenizer, `pad_token = eos_token`, and `enable_thinking=False` Gate (CPU):**
   Verify `Qwen/Qwen3-0.6B` tokenizer downloads to `~/.cache/huggingface`, sets `pad_token = eos_token`, and formats prompts with `enable_thinking=False`:
   ```bash
   ~/.venvs/lora-banking77/bin/python -c "
   from transformers import AutoTokenizer
   tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B')
   tok.pad_token = tok.eos_token
   prompt = tok.apply_chat_template(
       [{'role': 'system', 'content': 'Classify the banking query into exactly one of these 77 intents. Reply with only the intent name.'},
        {'role': 'user', 'content': 'my card was lost'}],
       tokenize=False,
       add_generation_prompt=True,
       enable_thinking=False,
   )
   assert '<think>' in prompt and '</think>' in prompt, 'Expected thinking tags with enable_thinking=False'
   assert tok.pad_token_id == tok.eos_token_id
   print('Tokenizer & chat template OK. Prompt tail:', repr(prompt[-60:]))
   "
   ```

3. **Assistant-Only Loss Masking Verification (CPU):**
   Verify that when `prompt` and `completion` are tokenized, **every prompt token** (including `<think>\n\n</think>\n\n`) can be masked with `-100` and **only** the intent label + `<|im_end|>` receives training loss:
   - Prompt token count `N = len(tok(prompt, add_special_tokens=False)["input_ids"])`
   - Full sequence `full_ids = tok(prompt + "lost_or_stolen_card" + tok.eos_token, add_special_tokens=False)["input_ids"]`
   - Labels `[-100] * N + full_ids[N:]`
   - Assert `len(full_ids) < 256` (no truncation at `max_len=256`) and no double-EOS at the end.

4. **Dataset Access & Label Integrity Gate (CPU):**
   Verify `PolyAI/banking77` is reachable and has `10,003` train / `3,080` test rows and `77` labels (without training or tuning on test):
   ```bash
   ~/.venvs/lora-banking77/bin/python -c "
   from datasets import load_dataset
   ds = load_dataset('PolyAI/banking77')
   labels = ds['train'].features['label'].names
   assert len(ds['train']) == 10003
   assert len(ds['test']) == 3080
   assert len(labels) == 77
   assert 'Refund_not_showing_up' in labels
   assert 'reverted_card_payment?' in labels
   print('Dataset gate OK:', len(ds['train']), 'train /', len(ds['test']), 'test /', len(labels), 'labels')
   "
   ```

5. **Code Skeleton & FastAPI Validation Gate (CPU):**
   - Syntax-check all 5 scripts (`python -m py_compile src/*.py`).
   - Run `python src/train.py --help` to verify CLI flags (`--smoke`).
   - Verify `clean_prediction()` in `src/baseline.py` / `src/evaluate.py` strips `<think>...</think>`, quotes, backticks, and whitespace while preserving `Refund_not_showing_up` and `reverted_card_payment?`.

---

### Step 0.5 — Automated CPU Gate Test Suite (`tests/test_day0_gate.py`)
Create a fast, CPU-only `pytest` file (`lora-banking77/tests/test_day0_gate.py`) covering:
1. **Core package imports** (`torch`, `transformers`, `peft`, `trl`, `datasets`, `accelerate`, `sklearn`, `fastapi`, `uvicorn`).
2. **`clean_prediction()` unit tests** (handles `<think>...</think>`, backticks, multi-line outputs, and preserves `Refund_not_showing_up` & `reverted_card_payment?`).
3. **Tokenizer & `-100` assistant-only masking check** (uses `Qwen/Qwen3-0.6B` tokenizer from local cache or HF, asserts `pad_token == eos_token`, `enable_thinking=False`, no double-EOS, and `len(prompt + completion) < 256`).
4. **FastAPI schema validation test** (`TestClient` on `src/app.py` with mocked predictor state: empty `"   "` returns `422`, valid query returns `{"intent": ..., "valid": ...}`).

Run on CPU with:
```bash
CUDA_VISIBLE_DEVICES="" ~/.venvs/lora-banking77/bin/pytest -v tests/test_day0_gate.py
```

---

## 3. Day 0 Gate Check Summary Table

| Gate | Runs On | What It Proves | Blocking? |
|---|---|---|---|
| **G0.1 Dependency Install** | CPU | All required libraries installed in `~/.venvs/lora-banking77` alongside `torch==2.11.0+cu128` | Yes |
| **G0.2 GPU `bf16` Probe** | GPU | RTX 5060 (`sm_120`) detected and `bf16` matmul works | Yes |
| **G0.3 Tokenizer & Masking** | CPU | `enable_thinking=False`, `pad_token = eos_token`, assistant-only `-100` masking verified | Yes |
| **G0.4 Dataset Integrity** | CPU | `PolyAI/banking77` reachable (`10,003 / 3,080 / 77` labels) | Yes |
| **G0.5 `pytest` CPU Suite** | CPU | Parsing, masking, and FastAPI schema tests pass with `CUDA_VISIBLE_DEVICES=""` | Yes |

---

## 4. Day 0 Explain-Back Questions (Answer Before Day 1)
1. Why do we run `tests/test_day0_gate.py` with `CUDA_VISIBLE_DEVICES=""` on CPU before touching GPU training?
2. Why do we store `~/.venvs/lora-banking77` and `~/.cache/huggingface` on Linux ext4 instead of `/mnt/c/...`?
3. Why must `clean_prediction()` preserve uppercase `R` in `Refund_not_showing_up` and `?` in `reverted_card_payment?`?
