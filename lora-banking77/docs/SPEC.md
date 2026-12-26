# Technical Specification (`SPEC.md`)

> Historical design notes. For current results, commands and release behavior, see the [project README](../../README.md).


## 1. Dataset & Splits
- **Source:** Hugging Face `PolyAI/banking77` (default, 13,083 total queries, 77 intents), or local CSVs via `python src/prepare_data.py --local-csv` (`../../DATA/banking77-train.csv` and `../../DATA/banking77-test.csv` with `text,category` columns).
  - Upstream train: `10,003` rows
  - Upstream test: `3,080` rows
- **Local Splits (`seed=42`, stratified by `label`):**
  - `data/train.jsonl`: `9,000` rows (used for LoRA training and TF-IDF fitting)
  - `data/val.jsonl`: `1,003` rows (used for baselines and training validation)
  - `data/test.jsonl`: `3,080` rows (**sealed** until final evaluation in `src/evaluate.py`)
- **CWD-Independent Paths (`src/utils.py`):**
  - `PROJECT_ROOT = Path(__file__).resolve().parent.parent` (`lora-banking77/`)
  - `DATA_DIR = PROJECT_ROOT / "data"`
  - `OUTPUTS_DIR = PROJECT_ROOT / "outputs"`
  - All `src/*.py` scripts import from `src.utils` (or `utils` when run inside `lora-banking77/`), so they work identically whether invoked from the repo root or `lora-banking77/`.

## 2. Exact Data & Output Schemas

### `data/labels.json`
JSON array of 77 canonical Banking77 intent strings (sorted alphabetically when loaded from `--local-csv`, or `features["label"].names` from HF Hub):
```json
[
  "activate_my_card",
  "age_limit",
  "..."
]
```

### `data/{train,val,test}.jsonl`
Each line in `train.jsonl`, `val.jsonl`, and `test.jsonl` is a UTF-8 JSON object with 4 fields:
```json
{
  "text": "I lost my card yesterday, how do I freeze it?",
  "label": "lost_or_stolen_card",
  "prompt": "<|im_start|>system\nClassify the banking query into exactly one of these 77 intents. Reply with only the intent name.<|im_end|>\n<|im_start|>user\nI lost my card yesterday, how do I freeze it?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
  "completion": "lost_or_stolen_card<|im_end|>"
}
```
- `text` (`string`): raw customer banking query string
- `label` (`string`): canonical Banking77 intent name (e.g., `lost_or_stolen_card`)
- `prompt` (`string`): Qwen3 chat-templated prompt with `enable_thinking=False` and `add_generation_prompt=True`
- `completion` (`string`): `{label}{tokenizer.eos_token}` (e.g., `lost_or_stolen_card<|im_end|>`)

**System Prompt (`utils.SYSTEM_PROMPT`):**
> `Classify the banking query into exactly one of these 77 intents. Reply with only the intent name.`

**Why `prompt` + `completion`:**
TRL `SFTTrainer` natively masks all `prompt` tokens with `-100` when given `prompt` and `completion` fields, ensuring training loss is computed **only** on the assistant reply (the intent name + EOS token).

### `outputs/results.json`
Written by `src/baseline.py` (`baselines_val`) before training and updated by `src/evaluate.py` (`final_test`) after single final evaluation:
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
  },
  "final_test": {
    "base_qwen3_zeroshot": {
      "split": "test (3080)",
      "accuracy": 0.0,
      "macro_f1": 0.0,
      "valid_label_rate": 0.0
    },
    "lora_qwen3": {
      "split": "test (3080)",
      "accuracy": 0.0,
      "macro_f1": 0.0,
      "valid_label_rate": 0.0
    }
  }
}
```
*(Placeholder `0.0` values illustrate types only; actual metrics are populated at runtime by `baseline.py` and `evaluate.py`.)*

### `outputs/failures.json`
Written by `src/evaluate.py` — a JSON array of up to 10 misclassified test examples where `lora_prediction != true_label`:
```json
[
  {
    "text": "raw customer query string",
    "true_label": "canonical_intent_name",
    "base_prediction": "base_model_output",
    "lora_prediction": "lora_model_output"
  }
]
```

## 3. Locked Model & Training Config
- **Base Model:** `Qwen/Qwen3-0.6B`
- **Tokenizer:** `tokenizer.pad_token = tokenizer.eos_token`
- **LoRA Config:**
  - `r = 16`
  - `lora_alpha = 32`
  - `lora_dropout = 0.05`
  - `bias = "none"`
  - `task_type = "CAUSAL_LM"`
  - `target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`
- **Training Args (`SFTConfig`):**
  - `num_train_epochs = 3` (or `1` epoch on `2,000` examples with `--smoke`)
  - `learning_rate = 2e-4`
  - `lr_scheduler_type = "cosine"`
  - `warmup_ratio = 0.03`
  - `per_device_train_batch_size = 4`
  - `gradient_accumulation_steps = 4` (effective batch size = `16`)
  - `max_length = 256`
  - `bf16 = True`
  - `gradient_checkpointing = True`
  - `optim = "adamw_torch_fused"`

## 4. File Structure
```text
lora-banking77/
├── README.md
├── AGENTS.md
├── requirements.txt
├── .gitignore
├── docs/
│   ├── PRD.md
│   ├── SPEC.md
│   ├── ARCHITECTURE.md
│   ├── IMPLEMENTATION_PLAN.md
│   ├── TESTING.md
│   └── DECISIONS.md
├── data/
│   └── .gitkeep
├── outputs/
│   └── .gitkeep
└── src/
    ├── utils.py
    ├── prepare_data.py
    ├── baseline.py
    ├── train.py
    ├── evaluate.py
    └── app.py
```

## 5. Evaluation Metrics
Evaluated using greedy decoding (`do_sample=False`, `max_new_tokens=20`):
- **Accuracy:** Exact string match against the ground-truth canonical Banking77 intent label.
- **Macro-F1:** Unweighted mean F1 across all 77 canonical classes (`zero_division=0`). Invalid outputs count as wrong predictions.
- **Valid-Label Rate:** Percentage of model outputs that exactly match one of the 77 canonical labels (after stripping whitespace/`<think>` tags via `utils.clean_prediction()`).
- **Failure Examples:** Up to 10 misclassified test examples saved to `outputs/failures.json` with `text`, `true_label`, `base_prediction`, and `lora_prediction`.

## 6. FastAPI Serving Endpoints (`src/app.py`)
Run locally with `uvicorn src.app:app --host 127.0.0.1 --port 8000` (loads `data/labels.json`, `Qwen/Qwen3-0.6B`, and `outputs/adapter/` once during FastAPI `lifespan`):

- **`GET /`** (`200 OK`, `text/html`): Serves the minimal interactive HTML demo page with 5 example banking queries.
- **`GET /health`** (`200 OK`, `application/json`): Reports model and LoRA adapter readiness (`HealthResponse`):
  ```json
  {
    "status": "ok",
    "model_loaded": true,
    "adapter_loaded": true,
    "num_labels": 77,
    "detail": null
  }
  ```
  When weights or `data/labels.json` failed to load, returns `"status": "unavailable"` with `"detail"` describing the error.
- **`POST /predict`** (`application/json`):
  - **Request (`PredictRequest`):** `{"text": "<banking query>"}`
  - **`200 OK` (`PredictResponse`):** `{"intent": "<cleaned prediction>", "valid": true}` (`valid` is `true` iff `intent` is in the 77 canonical labels).
  - **`422 Unprocessable Entity`:** Empty or whitespace-only `text` (`{"detail": "text must not be empty"}`).
  - **`503 Service Unavailable`:** Model, tokenizer, or `label_set` not loaded.
