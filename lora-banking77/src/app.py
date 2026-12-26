"""Banking77 local inference API and browser playground."""

import json
import logging
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from peft import PeftModel
from pydantic import BaseModel, Field

if __package__:
    from .runtime import generate, load_base, load_tokenizer
    from .utils import DATA_DIR, OUTPUTS_DIR, PROJECT_ROOT, SYSTEM_PROMPT
else:
    from runtime import generate, load_base, load_tokenizer
    from utils import DATA_DIR, OUTPUTS_DIR, PROJECT_ROOT, SYSTEM_PROMPT

ADAPTER_DIR = OUTPUTS_DIR / "adapter"
LABELS_PATH = DATA_DIR / "labels.json"
WEB = PROJECT_ROOT / "web"
logger = logging.getLogger("uvicorn.error")
state: dict = {}
inference_lock = Lock()


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500, examples=["I lost my debit card."])


class PredictResponse(BaseModel):
    intent: str
    valid: bool = Field(description="The generated label belongs to the Banking77 vocabulary.")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    adapter_loaded: bool
    num_labels: int
    detail: str | None = None


def load_classifier() -> None:
    if not LABELS_PATH.is_file():
        state["error"] = "Missing labels. Restore data/labels.json and restart the server."
        return
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    if (
        not isinstance(labels, list)
        or not labels
        or not all(isinstance(x, str) and x for x in labels)
    ):
        raise ValueError("Expected an array of nonempty intent names")
    state["labels"] = labels
    state["label_set"] = set(labels)
    if not ADAPTER_DIR.is_dir():
        state["error"] = "Missing LoRA adapter. Restore outputs/adapter and restart the server."
        return

    tokenizer = load_tokenizer()
    base = load_base()
    model = PeftModel.from_pretrained(base, str(ADAPTER_DIR))
    model.eval()
    state.update(tokenizer=tokenizer, model=model)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.clear()
    try:
        load_classifier()
    except Exception:
        # Keep paths, environment details and stack traces out of browser responses.
        logger.exception("Banking77 startup failed")
        state["error"] = "Could not load the classifier. Check the server log and restart."
    try:
        yield
    finally:
        state.clear()


app = FastAPI(
    title="Banking77",
    description="Classify one English banking message with Qwen3-0.6B and LoRA.",
    lifespan=lifespan,
)
app.mount("/assets", StaticFiles(directory=WEB), name="assets")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(
        WEB / "index.html",
        headers={
            "Content-Security-Policy": "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
            "Referrer-Policy": "no-referrer",
        },
    )


@app.get("/health")
def health() -> HealthResponse:
    """Check availability without running inference."""
    ready = state.get("model") is not None and state.get("tokenizer") is not None
    return HealthResponse(
        status="ok" if ready else "unavailable",
        model_loaded=ready,
        adapter_loaded=ready,
        num_labels=len(state.get("label_set", ())),
        detail=None if ready else state.get("error", "Classifier unavailable"),
    )


@app.get("/intents")
def intents() -> list[str]:
    """List the canonical label strings, including case and punctuation."""
    if not state.get("labels"):
        raise HTTPException(503, "Label vocabulary unavailable")
    return state["labels"]


@app.get("/report")
def report() -> dict:
    """Return the published experiment, independently of any local training run."""
    folder = PROJECT_ROOT / "outputs"
    try:
        return {
            name: json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
            for name in ("results", "validation")
        }
    except (OSError, ValueError) as exc:
        raise HTTPException(503, "Published evaluation unavailable") from exc


@app.post("/predict")
def predict(req: PredictRequest) -> PredictResponse:
    """Generate a single intent. A valid label can still be a wrong prediction."""
    query = req.text.strip()
    if not query:
        raise HTTPException(422, "Enter a banking message.")
    if "<|im_start|>" in query or "<|im_end|>" in query or "<|endoftext|>" in query:
        raise HTTPException(422, "Remove chat template tokens from the message.")
    if state.get("model") is None:
        raise HTTPException(503, state.get("error", "Classifier unavailable"))
    # A single local GPU serves one generation at a time. Bound the queue in the API.
    if not inference_lock.acquire(blocking=False):
        raise HTTPException(
            429, "Classifier busy. Try again shortly.", headers={"Retry-After": "1"}
        )
    try:
        tokenizer = state["tokenizer"]
        prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        (intent,) = generate(state["model"], tokenizer, [prompt])
        return PredictResponse(intent=intent, valid=intent in state["label_set"])
    except RuntimeError as exc:
        logger.exception("Prediction failed")
        raise HTTPException(503, "Prediction failed. Check the server log.") from exc
    finally:
        inference_lock.release()
