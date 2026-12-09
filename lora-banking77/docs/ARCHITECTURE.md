# System Architecture

This project follows a linear, leak-free 6-stage pipeline from raw Hugging Face (or local CSV) data to a local FastAPI demo, backed by shared utilities (`src/utils.py`) and an offline CPU test suite (`../tests/`).

```text
+-------------------------------------------------------------------------+
| 0. SHARED UTILITIES (src/utils.py)                                      |
|    PROJECT_ROOT, DATA_DIR, OUTPUTS_DIR (CWD-independent paths)          |
|    MODEL_NAME ("Qwen/Qwen3-0.6B"), SYSTEM_PROMPT                        |
|    clean_prediction(), load_jsonl(), save_jsonl()                       |
+-------------------------------------------------------------------------+
                                    | (imported by all src/*.py)
                                    v
+-------------------------------------------------------------------------+
| 1. DATA PREPARATION (src/prepare_data.py)                               |
|    PolyAI/banking77 (default) or --local-csv (../../DATA/*.csv)         |
|      |-- Stratified split (seed=42) --> data/train.jsonl (9,000)        |
|      |                              --> data/val.jsonl   (1,003)        |
|      |-- Sealed copy                --> data/test.jsonl  (3,080)        |
|      |-- Canonical intents          --> data/labels.json (77)           |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| 2. CHAT FORMATTING (Qwen3-0.6B Tokenizer)                               |
|    System + User prompt (enable_thinking=False)                         |
|    Completion: "{intent_name}<|im_end|>"                                |
|    pad_token = eos_token                                                |
|    Loss mask: -100 on prompt tokens, loss ONLY on assistant reply       |
+-------------------------------------------------------------------------+
                                    |
          +-------------------------+-------------------------+
          |                                                   |
          v                                                   v
+-----------------------------------+     +-------------------------------+
| 3a. BASELINES (src/baseline.py)   |     | 3b. LORA TRAIN (src/train.py) |
|  - TF-IDF + LogisticRegression    |     |  - Qwen3-0.6B (bf16, frozen)  |
|  - Base Qwen3-0.6B zero-shot      |     |  - LoRA r=16, alpha=32        |
|    (500 val, greedy, max 20 tok)  |     |  - 7 attn+MLP target modules  |
|  -> Saved to outputs/results.json |     |  - SFTTrainer (3 epochs)      |
+-----------------------------------+     |  -> Saved to outputs/adapter/ |
                                          +-------------------------------+
                                                          |
          +-----------------------------------------------+
          |
          v
+-------------------------------------------------------------------------+
| 4. SEALED EVALUATION (src/evaluate.py)                                  |
|    Runs ONCE on data/test.jsonl (3,080 queries)                         |
|    Compares Base Qwen3-0.6B vs. Qwen3-0.6B + LoRA (outputs/adapter/)    |
|    Outputs: outputs/results.json["final_test"] + outputs/failures.json  |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| 5. LOCAL SERVING (src/app.py)                                           |
|    FastAPI server + HTML demo (5 example queries)                       |
|    GET  /         -> HTML UI                                            |
|    GET  /health   -> {"status", "model_loaded", "adapter_loaded", ...}  |
|    POST /predict  -> {"intent": "...", "valid": true} (422/503 guards)  |
+-------------------------------------------------------------------------+
```

## Module Breakdown & Testing Integration

| Component | Responsibility |
| --- | --- |
| `src/utils.py` | Anchors `PROJECT_ROOT`, `DATA_DIR`, and `OUTPUTS_DIR`; centralizes `MODEL_NAME`, `SYSTEM_PROMPT`, `clean_prediction()`, `load_jsonl()`, and `save_jsonl()` so training, eval, and serving stay identical. |
| `src/prepare_data.py` | Loads `PolyAI/banking77` (or `../../DATA/banking77-{train,test}.csv` with `--local-csv`), writes `data/labels.json`, and formats `train`/`val`/`test` JSONL splits. |
| `src/baseline.py` | Evaluates TF-IDF + LogisticRegression and Base `Qwen/Qwen3-0.6B` zero-shot on `data/val.jsonl`, writing `outputs/results.json["baselines_val"]`. |
| `src/train.py` | Enforces the `outputs/results.json` baseline gate, runs `--smoke` (2,000 rows, 1 epoch) or full (3 epochs) LoRA `SFTTrainer`, and saves `outputs/adapter/`. |
| `src/evaluate.py` | Runs once on sealed `data/test.jsonl`, freeing GPU memory between Base and LoRA passes, and writes `final_test` metrics + 10 `outputs/failures.json` examples. |
| `src/app.py` | Loads base model + LoRA adapter once in FastAPI `lifespan` and serves `GET /`, `GET /health`, and `POST /predict`. |
| `../tests/` | CPU-only `pytest` suite (mocked model/tokenizer + `FastAPI TestClient`) that verifies `utils.py`, data formatting/splits, baseline/eval metrics, `train.py` gate/hyperparameters, and API endpoints without GPU or HF Hub downloads. |
