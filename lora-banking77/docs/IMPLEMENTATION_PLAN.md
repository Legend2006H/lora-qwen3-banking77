# Day 1–7 Implementation Plan

> Historical design notes. For current results, commands and release behavior, see the [project README](../../README.md).


> **Rule:** Run the **Gate Check** (see `docs/TESTING.md`) *before* Day 3 smoke training. Answer the explain-back questions at the end of each day before moving on.

---

## Day 0: Environment & CPU Test Gate Check (Before Any Training)
- Run the offline CPU `pytest` suite (`pytest` from repo root) to verify `src/utils.py`, data formatting, baseline/eval logic, locked training config, and FastAPI routes before spending GPU time.
- Verify Python, PyTorch CUDA, GPU detection (`RTX 5060`), `bf16` support, and Hugging Face access for `Qwen/Qwen3-0.6B` and `PolyAI/banking77`.
- **Explain-back:**
  1. Why do we verify `torch.cuda.is_bf16_supported()` before training?
  2. Why is 8GB VRAM tight for LLM training, and what two settings keep us under budget?

## Day 1: Data Preparation & Chat Formatting (`src/prepare_data.py`, `src/utils.py`)
- Centralize anchored paths (`DATA_DIR`, `OUTPUTS_DIR`), `SYSTEM_PROMPT`, `clean_prediction()`, and JSONL helpers in `src/utils.py`.
- Download `PolyAI/banking77` (or pass `--local-csv` for `../../DATA/banking77-{train,test}.csv`), verify 10,003 train / 3,080 test rows and 77 unique intents.
- Create stratified `9,000` train / `1,003` val split (`seed=42`) and keep `3,080` test sealed.
- Format all splits using Qwen3 chat template (`enable_thinking=False`) with `prompt` + `completion`.
- **Explain-back:**
  1. Why do we split 10,003 into 9,000 / 1,003 instead of training on all 10,003?
  2. Why do we set `enable_thinking=False` and compute loss only on the assistant reply?

## Day 2: Pre-Training Baselines (`src/baseline.py`)
- Fit TF-IDF + Logistic Regression on `9,000` train and evaluate on `1,003` val.
- Evaluate frozen `Qwen/Qwen3-0.6B` zero-shot on `500` val examples (greedy, max 20 tokens).
- Save both results to `outputs/results.json`.
- **Explain-back:**
  1. Why must baselines be recorded *before* LoRA training starts?
  2. Why do we measure `valid_label_rate` in addition to `accuracy` for a generative LLM?

## Day 3: Smoke Run (`python src/train.py --smoke`)
- Run 1-epoch LoRA training on `2,000` training examples to verify no OOM, loss decreases, and adapter saves cleanly to `outputs/adapter/`.
- **Explain-back:**
  1. What do `r=16` and `lora_alpha=32` control?
  2. Why do we target all 7 linear layers (`q, k, v, o, gate, up, down`) instead of just `q_proj` and `v_proj`?

## Day 4: Full LoRA Training (`python src/train.py`)
- Run full 3-epoch LoRA training on `9,000` examples with `eval_strategy="epoch"`.
- Monitor peak VRAM (<8GB) and validation loss per epoch.
- **Explain-back:**
  1. What does `gradient_accumulation_steps=4` with `batch_size=4` achieve?
  2. Why do we use `gradient_checkpointing=True` and what is its trade-off?

## Day 5: Single Final Evaluation (`python src/evaluate.py`)
- Unseal `data/test.jsonl` (3,080 queries) **once**.
- Compare Base `Qwen3-0.6B` vs. `Qwen3-0.6B + LoRA` on accuracy, macro-F1, and valid-label rate.
- Save 10 real failure examples and update `README.md` with honest numbers.
- **Explain-back:**
  1. Why is `macro-F1` useful alongside `accuracy` on 77 classes?
  2. Why do we touch `data/test.jsonl` only once at the very end?

## Day 6: Local FastAPI + HTML Demo (`src/app.py`)
- Launch `uvicorn src.app:app --host 127.0.0.1 --port 8000` (uses `src/utils.py` paths so it works from either repo root or `lora-banking77/`).
- Check `GET /health`, test `POST /predict`, and try the 5 example queries in the browser UI (`GET /`).
- **Explain-back:**
  1. Why is `model.eval()` and `torch.no_grad()` important during serving?
  2. Why does the API return `"valid": true/false`?

## Day 7: Cleanup, Documentation Review & Local Wrap-Up
- Re-run `pytest` from repo root to confirm all CPU unit/API tests still pass.
- Confirm all results in `README.md` match `outputs/results.json` / evaluation output.
- Verify no secrets, large weights, or fabricated numbers are committed.
- **Explain-back:**
  1. What are the 5 key limitations of this classifier?
  2. When would TF-IDF + Logistic Regression be a better choice in production than a 0.6B LoRA model?
