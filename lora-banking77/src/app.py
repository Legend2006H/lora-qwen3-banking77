"""
Local FastAPI inference service + minimal HTML demo for Qwen3-0.6B + LoRA.

WHY THIS SCRIPT EXISTS:
Lets you interactively test the trained LoRA adapter in a browser or via curl
using the exact same chat prompt and greedy decoding used during evaluation.
Run with: `uvicorn src.app:app --host 127.0.0.1 --port 8000`
"""

import json
import os
from contextlib import asynccontextmanager

# Optional Hub kernels can require Triton, which is absent in this Windows environment.
# Set this before importing the model stack so the demo uses native PyTorch layers.
# Avoid Triton C-compiler errors and Hub kernel fetches unless explicitly enabled.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from peft import PeftModel
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from src.utils import DATA_DIR, MODEL_NAME, OUTPUTS_DIR, SYSTEM_PROMPT, clean_prediction
except ImportError:
    from utils import DATA_DIR, MODEL_NAME, OUTPUTS_DIR, SYSTEM_PROMPT, clean_prediction

ADAPTER_DIR = OUTPUTS_DIR / "adapter"
LABELS_PATH = DATA_DIR / "labels.json"

state: dict = {}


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


@asynccontextmanager
async def lifespan(app: FastAPI):
    # WHY load once in lifespan:
    # Loading weights on every HTTP request would take seconds and exhaust GPU memory.
    state.clear()
    state["model_loaded"] = False
    state["adapter_loaded"] = False

    if not LABELS_PATH.exists():
        state["error"] = f"Labels file not found: {LABELS_PATH}"
        yield
        state.clear()
        return

    if not ADAPTER_DIR.exists():
        state["error"] = f"Adapter directory not found: {ADAPTER_DIR}"
        yield
        state.clear()
        return

    try:
        labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
        state["label_set"] = set(labels)

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        tokenizer.pad_token = tokenizer.eos_token
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        state["model_loaded"] = True

        model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
        model.eval()
        state["adapter_loaded"] = True
        state["tokenizer"] = tokenizer
        state["model"] = model
    except Exception as exc:
        state["error"] = str(exc)

    yield
    state.clear()


app = FastAPI(title="Qwen3-0.6B Banking77 LoRA Classifier", lifespan=lifespan)


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Banking77 LoRA Classifier</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 680px; margin: 40px auto; padding: 0 16px; }
    input[type="text"] { width: 100%; padding: 10px; font-size: 16px; box-sizing: border-box; }
    button { margin-top: 10px; padding: 10px 18px; font-size: 15px; cursor: pointer; }
    .examples button { margin: 4px 6px 4px 0; padding: 6px 10px; font-size: 13px; }
    .result { margin-top: 20px; padding: 14px; background: #f4f4f6; border-radius: 6px; }
  </style>
</head>
<body>
  <h2>Qwen3-0.6B + LoRA (Banking77)</h2>
  <p>Classifies a short banking query into 1 of 77 intents.</p>
  <input id="query" type="text" placeholder="Type a banking query..." />
  <button onclick="classify()">Classify Intent</button>
  <div class="examples">
    <p><strong>Examples:</strong></p>
    <button onclick="useExample('my card was lost')">my card was lost</button>
    <button onclick="useExample('why was my transfer declined?')">why was my transfer declined?</button>
    <button onclick="useExample('how long does a new card take to arrive?')">how long does a new card take to arrive?</button>
    <button onclick="useExample('i forgot my app passcode')">i forgot my app passcode</button>
    <button onclick="useExample('there is a charge i do not recognize')">there is a charge i do not recognize</button>
  </div>
  <div id="result" class="result" style="display:none;"></div>
  <script>
    function useExample(text) {
      document.getElementById('query').value = text;
      classify();
    }
    async function classify() {
      const text = document.getElementById('query').value;
      const res = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text })
      });
      const data = await res.json();
      const box = document.getElementById('result');
      box.style.display = 'block';
      box.innerHTML = res.ok
        ? `<strong>Intent:</strong> <code>${data.intent}</code> &nbsp;|&nbsp; <strong>Valid:</strong> ${data.valid}`
        : `<strong>Error:</strong> ${data.detail || 'Request failed'}`;
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_PAGE


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report base model and LoRA adapter readiness."""
    model_loaded = bool(state.get("model_loaded") and state.get("model") is not None)
    adapter_loaded = bool(state.get("adapter_loaded") and state.get("model") is not None)
    ready = model_loaded and adapter_loaded
    return HealthResponse(
        status="ok" if ready else "unavailable",
        model_loaded=model_loaded,
        adapter_loaded=adapter_loaded,
        num_labels=len(state.get("label_set", ())),
        detail=None if ready else state.get("error", "Model/adapter not loaded"),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    query = req.text.strip()
    if not query:
        raise HTTPException(status_code=422, detail="text must not be empty")

    tokenizer = state.get("tokenizer")
    model = state.get("model")
    label_set = state.get("label_set")
    if tokenizer is None or model is None or label_set is None:
        raise HTTPException(
            status_code=503,
            detail=state.get("error", "Model/adapter not loaded"),
        )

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
