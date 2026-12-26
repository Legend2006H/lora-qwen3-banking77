# Day 6 Implementation Plan: Local FastAPI + HTML Demo (`src/app.py`)

> Historical design notes. For current results, commands and release behavior, see the [project README](../../README.md).


> **Purpose:** Serve the fine-tuned `Qwen/Qwen3-0.6B` + LoRA adapter (`outputs/adapter/`) locally via FastAPI (`src/app.py`) with a minimal interactive HTML demo (`GET /`), a readiness endpoint (`GET /health`), and a greedy-decoding classification endpoint (`POST /predict`).
> **Rule:** Serving must use the exact same `SYSTEM_PROMPT`, `enable_thinking=False` chat template, `pad_token = eos_token`, `max_new_tokens=20`, `do_sample=False`, and `clean_prediction()` helper from `src/utils.py` used during training and Day 5 evaluation—zero train-serve skew.

---

## 1. Prerequisites & Current Workspace State

Before running Day 6 steps, confirm Days 0–5 are complete:
- **Virtual environment (Linux ext4):** `~/.venvs/lora-banking77` (Python `3.12.16`) with `torch`, `transformers`, `peft`, `fastapi`, `uvicorn`, `pytest`, `httpx`.
- **Environment variables (avoid OneDrive `/mnt/c` I/O churn):**
  ```bash
  export HF_HOME="$HOME/.cache/huggingface"
  export TOKENIZERS_PARALLELISM=false
  ```
- **Required runtime artifacts on disk:**
  - `lora-banking77/data/labels.json`: 77 canonical Banking77 intent strings (from Day 1 `src/prepare_data.py`).
  - `lora-banking77/outputs/adapter/`: Trained LoRA adapter weights and config (`adapter_model.safetensors`, `adapter_config.json`) from Day 4 `src/train.py`.
- **Observed codebase state in `lora-banking77/`:**
  - `src/app.py` (206 lines) and `src/utils.py` (50 lines) are implemented.
  - Offline CPU unit tests for `src/app.py` live in `../tests/test_app.py` and `tests/test_day0_gate.py`.

---

## 2. Detailed Design: `lora-banking77/src/app.py`

### 2.1 Anchored Paths & Shared Imports
```python
try:
    from src.utils import DATA_DIR, MODEL_NAME, OUTPUTS_DIR, SYSTEM_PROMPT, clean_prediction
except ImportError:
    from utils import DATA_DIR, MODEL_NAME, OUTPUTS_DIR, SYSTEM_PROMPT, clean_prediction

ADAPTER_DIR = OUTPUTS_DIR / "adapter"
LABELS_PATH = DATA_DIR / "labels.json"
```
- **Why:** `DATA_DIR` and `OUTPUTS_DIR` resolve relative to `PROJECT_ROOT` (`lora-banking77/`), so `uvicorn src.app:app` works reliably when run from `lora-banking77/`, and `tests/test_app.py` can import `app` via `lora-banking77/src` on `sys.path` and `monkeypatch` `LABELS_PATH` and `ADAPTER_DIR` to `tmp_path`.

### 2.2 Single-Load `lifespan` & Global `state`
```python
state: dict = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    state.clear()
    state["model_loaded"] = False
    state["adapter_loaded"] = False
    ...
```
1. **Why load once in `lifespan`:** Loading `Qwen/Qwen3-0.6B` (`~1.2 GB` in `bfloat16`) and the PEFT LoRA adapter on every HTTP request would add seconds of latency per call and exhaust 8GB VRAM.
2. **Startup sequence:**
   - Checks `LABELS_PATH.exists()`; if missing, records `state["error"] = f"Labels file not found: {LABELS_PATH}"` and yields cleanly (server starts in `"unavailable"` state rather than crashing).
   - Checks `ADAPTER_DIR.exists()`; if missing, records `state["error"] = f"Adapter directory not found: {ADAPTER_DIR}"` and yields cleanly.
   - Loads `labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))` and stores `state["label_set"] = set(labels)`.
   - Loads `AutoTokenizer.from_pretrained(MODEL_NAME)` and sets `tokenizer.pad_token = tokenizer.eos_token`.
   - Loads `AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, device_map="auto")` and sets `state["model_loaded"] = True`.
   - Wraps base weights with `PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))`, calls `model.eval()`, sets `state["adapter_loaded"] = True`, and stores `state["tokenizer"]` and `state["model"]`.
   - Catches any `Exception as exc` into `state["error"] = str(exc)`.
   - On shutdown (after `yield`), calls `state.clear()`.

### 2.3 Pydantic Request & Response Schemas
```python
class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    intent: str
    valid: bool

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    adapter_loaded: bool
    num_labels: int
    detail: str | None = None
```

### 2.4 Endpoints & Inference Behavior

| Method & Path | Response Model / Type | Status Codes | Behavior |
|---|---|---|---|
| `GET /` | `HTMLResponse` | `200` | Serves `HTML_PAGE` (`"Qwen3-0.6B + LoRA (Banking77)"`) with text input, `Classify Intent` button, and 5 clickable example queries. |
| `GET /health` | `HealthResponse` | `200` | Returns `status="ok"` when `model_loaded` and `adapter_loaded` are both `True` and `model` is present; otherwise `status="unavailable"` with `detail` explaining why. |
| `POST /predict` | `PredictResponse` | `200`, `422`, `503` | Validates non-empty `text`, formats prompt with `enable_thinking=False`, runs greedy generation (`max_new_tokens=20`, `do_sample=False`), cleans output, and returns `{"intent": ..., "valid": ...}`. |

#### `POST /predict` Inference Pipeline
1. **Input validation (`422`):** `query = req.text.strip()`. If empty, raises `HTTPException(status_code=422, detail="text must not be empty")`. Missing `text` field in JSON also returns `422` via Pydantic validation.
2. **Readiness guard (`503`):** If `tokenizer is None or model is None or label_set is None`, raises `HTTPException(status_code=503, detail=state.get("error", "Model/adapter not loaded"))`.
3. **Chat formatting (zero train-serve skew):**
   ```python
   prompt = tokenizer.apply_chat_template(
       [
           {"role": "system", "content": SYSTEM_PROMPT},
           {"role": "user", "content": query},
       ],
       tokenize=False,
       add_generation_prompt=True,
       enable_thinking=False,
   )
   inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
   prompt_len = inputs["input_ids"].shape[1]
   ```
4. **Deterministic greedy decoding under `torch.no_grad()`:**
   ```python
   with torch.no_grad():
       out_ids = model.generate(
           **inputs,
           max_new_tokens=20,
           do_sample=False,
           pad_token_id=tokenizer.pad_token_id,
           eos_token_id=tokenizer.eos_token_id,
       )
   decoded = tokenizer.decode(out_ids[0][prompt_len:], skip_special_tokens=True)
   intent = clean_prediction(decoded)
   return PredictResponse(intent=intent, valid=(intent in label_set))
   ```
   - **Why `model.eval()` + `torch.no_grad()`:** `model.eval()` disables dropout (`lora_dropout=0.05`) for deterministic outputs; `torch.no_grad()` disables autograd graph construction, saving VRAM and speeding up inference.
   - **Why `valid` is returned (`intent in label_set`):** A generative causal LM is not constrained by a 77-way softmax head—it can occasionally emit an out-of-vocabulary string or truncated text. Returning `"valid": true/false` exposes this honestly to callers instead of masking invalid generations.

### 2.5 Interactive HTML Demo (`HTML_PAGE`)
The browser UI served at `GET /` includes a text input (`id="query"`), a `Classify Intent` button calling `fetch('/predict', ...)`, and 5 built-in example buttons:
1. `"my card was lost"`
2. `"why was my transfer declined?"`
3. `"how long does a new card take to arrive?"`
4. `"i forgot my app passcode"`
5. `"there is a charge i do not recognize"`

Results display `Intent: <data.intent> | Valid: <data.valid>` (or `Error: <data.detail>` on HTTP errors).

---

## 3. Step-by-Step Day 6 Execution Runbook

### Step 6.1 — Pre-Flight CPU API Unit Tests (Mocked, Zero GPU)
Run the offline FastAPI `TestClient` suite from the repository root:
```bash
cd <repository>
CUDA_VISIBLE_DEVICES="" ~/.venvs/lora-banking77/bin/pytest -v tests/test_app.py
CUDA_VISIBLE_DEVICES="" ~/.venvs/lora-banking77/bin/pytest -v lora-banking77/tests/test_day0_gate.py -k fastapi
```
**Expected outcome:** All tests pass (`GET /` returns `200`, `GET /health` reports `ok`/`unavailable`, `POST /predict` returns `200` for valid/invalid intents, `422` for empty/missing text, `503` when unloaded).

---

### Step 6.2 — Pre-Launch Artifact Check
Confirm `data/labels.json` and `outputs/adapter/` exist before starting `uvicorn`:
```bash
cd <repository>/lora-banking77
~/.venvs/lora-banking77/bin/python -c "
import json
from pathlib import Path
labels = json.loads(Path('data/labels.json').read_text(encoding='utf-8'))
assert len(labels) == 77, f'Expected 77 labels, got {len(labels)}'
adapter_dir = Path('outputs/adapter')
assert (adapter_dir / 'adapter_config.json').exists(), 'Missing adapter_config.json'
assert (adapter_dir / 'adapter_model.safetensors').exists(), 'Missing adapter_model.safetensors'
print('Serving prerequisites OK: 77 labels + outputs/adapter/ ready')
"
```

---

### Step 6.3 — Launch the Local FastAPI Server
Start `uvicorn` bound to localhost (`127.0.0.1:8000`) from `lora-banking77/`:
```bash
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
cd <repository>/lora-banking77

~/.venvs/lora-banking77/bin/uvicorn src.app:app --host 127.0.0.1 --port 8000
```
Wait for `Application startup complete.` and `Uvicorn running on http://127.0.0.1:8000`. Keep this terminal open while running Step 6.4 and Step 6.5 in a second terminal or browser.

---

### Step 6.4 — Live `curl` Smoke Checks (Second Terminal)
Verify `/health`, `/`, `/predict` across all 5 example queries, and the `422` empty-input guard:
```bash
# 1. Health check (expect status="ok", model_loaded=true, adapter_loaded=true, num_labels=77)
curl -s http://127.0.0.1:8000/health | python3 -m json.tool

# 2. HTML page check (expect HTTP 200 and title)
curl -s -o /dev/null -w "GET / -> HTTP %{http_code}\n" http://127.0.0.1:8000/

# 3. Classify the 5 example banking queries
for q in \
  "my card was lost" \
  "why was my transfer declined?" \
  "how long does a new card take to arrive?" \
  "i forgot my app passcode" \
  "there is a charge i do not recognize"; do
  echo -n "Query: $q -> "
  curl -s -X POST http://127.0.0.1:8000/predict \
    -H "Content-Type: application/json" \
    -d "{\"text\": \"$q\"}"
  echo ""
done

# 4. Empty/whitespace input guard (expect HTTP 422)
curl -s -o /dev/null -w "Empty text -> HTTP %{http_code}\n" \
  -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "   "}'
```
**Expected outcome:**
- `GET /health` returns `"status": "ok"`, `"model_loaded": true`, `"adapter_loaded": true`, `"num_labels": 77`, `"detail": null`.
- All 5 example queries return HTTP `200` with `"valid": true` and sensible Banking77 intent names.
- Whitespace-only `"   "` returns HTTP `422`.

---

### Step 6.5 — Interactive Browser UI Check & Shutdown
1. Open `http://127.0.0.1:8000/` in a local browser.
2. Click each of the 5 example buttons and type at least one custom banking query (plus an edge-case out-of-domain query to observe `"valid"` behavior).
3. Return to the `uvicorn` terminal and press `Ctrl+C` to trigger clean `lifespan` shutdown (`state.clear()`).

---

## 4. Day 6 Gate Check Summary Table

| Gate | Runs On | What It Proves | Blocking? |
|---|---|---|---|
| **G6.1 Mocked FastAPI Tests** | CPU | `tests/test_app.py` passes (`200`, `422`, `503`, `/health` ready/unavailable) | Yes |
| **G6.2 Artifact Readiness** | CPU | `data/labels.json` (77) and `outputs/adapter/` exist before launch | Yes |
| **G6.3 Server Startup** | GPU | `uvicorn src.app:app --host 127.0.0.1 --port 8000` loads base + LoRA once in `lifespan` without OOM | Yes |
| **G6.4 `curl` Smoke Suite** | GPU | `/health` returns `ok` (`77` labels), 5 example `/predict` calls return `200`, empty text returns `422` | Yes |
| **G6.5 Browser Demo Check** | GPU | `GET /` renders UI and classifies queries interactively; `Ctrl+C` exits cleanly | Yes |

---

## 5. Day 6 Explain-Back Questions (Answer Before Moving to Day 7)

1. **Why is `model.eval()` and `torch.no_grad()` important during serving?**
   - `model.eval()` switches layers like `lora_dropout=0.05` into deterministic inference mode so repeated identical queries do not get random dropout noise. `torch.no_grad()` disables PyTorch's autograd tape during `model.generate()`, cutting VRAM usage and avoiding unnecessary gradient bookkeeping.
2. **Why does the API return `"valid": true/false`?**
   - Unlike a fixed 77-class classification head, a generative causal LM (`Qwen3-0.6B` + LoRA) generates free-form tokens and can occasionally output a non-canonical label or truncated string. Checking `intent in label_set` and returning `"valid"` lets clients detect out-of-vocabulary outputs honestly rather than assuming every response is a valid Banking77 intent.
3. **Why does `src/app.py` load the base model and LoRA adapter inside `lifespan` instead of inside `predict()`, and what happens if `outputs/adapter/` is missing?**
   - Loading inside `lifespan` keeps the ~1.2 GB `bf16` model and adapter resident in memory across requests instead of reloading on every HTTP call (which would take seconds and risk OOM). If `outputs/adapter/` or `data/labels.json` is missing, `lifespan` records `state["error"]` and yields without crashing so `GET /health` reports `"status": "unavailable"` and `POST /predict` returns `503 Service Unavailable`.
