# LoRA Fine-Tuning Qwen3-0.6B on Banking77

Fine-tuning **Qwen/Qwen3-0.6B** with **LoRA** on **PolyAI/banking77** (77 banking intents) to turn a weak zero-shot small language model into a reliable intent classifier—and proving the gain with honest, pre-registered baselines and a sealed test set.

> **Example:** `"my card was lost"` -> `lost_or_stolen_card` (or `card_lost` depending on label mapping; canonical labels come directly from `PolyAI/banking77`).

---

## Problem

Small language models like `Qwen3-0.6B` (0.6B parameters) struggle out-of-the-box on fine-grained 77-way classification. Without task adaptation, zero-shot prompting typically scores **below 20% accuracy** because the model invents label names, writes conversational explanations, or confuses closely related banking intents (e.g., `card_arrival` vs. `card_delivery_estimate`).

## Method

1. **Data & Split:** Load `PolyAI/banking77` (13,083 queries across 77 intents: 10,003 train / 3,080 test). Split the 10,003 train set deterministically (`seed=42`) into **9,000 train** and **1,003 validation**. Keep the **3,080 test set sealed** until the single final evaluation.
2. **Chat Formatting & Loss Masking:** Format examples in Qwen chat format (`enable_thinking=False`) with `pad_token = eos_token`. Compute training loss **only on the assistant reply** (the intent name), not on the system prompt or user query.
3. **Baselines First:** Record **TF-IDF + Logistic Regression** and **Base Qwen3-0.6B zero-shot** (500 validation examples, greedy decoding, max 20 new tokens) in `outputs/results.json` *before* training.
4. **LoRA Fine-Tuning:** Train a lightweight LoRA adapter (`r=16`, `alpha=32`) on all 7 attention + MLP linear projections using `TRL SFTTrainer` in `bf16` on a single 8GB VRAM GPU (RTX 5060).
5. **Honest Evaluation:** Evaluate Base vs. LoRA on the sealed 3,080 test set once, reporting exact-match accuracy, macro-F1, valid-label rate, and 10 real failure examples.
6. **Local Demo:** Serve the trained adapter via FastAPI (`POST /predict`) with a minimal HTML page.

---

## Locked Training Configuration

| Parameter | Value |
|---|---|
| Base Model | `Qwen/Qwen3-0.6B` |
| Adapter | LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) |
| Target Modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Precision | `bf16` |
| Epochs | `3` |
| Learning Rate | `2e-4` (`cosine` scheduler, `3%` warmup) |
| Batch Size | `4` per device × `4` gradient accumulation (`16` effective) |
| Max Sequence Length | `256` |
| Optimizer | `adamw_torch_fused` |
| Gradient Checkpointing | Enabled |
| Tokenizer | `pad_token = eos_token` |
| Loss Scope | Assistant reply only |

---

## Results (3,080 Sealed Test Set)

| Model | Accuracy | Macro-F1 | Valid-Label Rate | Notes |
|---|---:|---:|---:|---|
| Base `Qwen3-0.6B` (zero-shot) | `0.00%` | `0.0000` | `0.00%` | Sealed test (3,080); `val (500)` was also `0.00%` / `0.0000` / `0.00%` |
| `Qwen3-0.6B` + LoRA (ours) | `92.60%` | `0.9271` | `99.74%` | Sealed test (3,080) |
| TF-IDF + Logistic Regression | `88.93%` | `0.8848` | `100.00%` | Measured on `val (1,003)`, not sealed test (linear baseline) |

*(Reference only—not used as our model: `WaseemGh98/waseem-bankassist-qwen3-lora` is a public adapter for comparison/sanity reference only.)*

---

## How to Run

```bash
# 1. Create and activate virtual environment, then install dependencies
pip install -r requirements.txt

# 2. Prepare train (9,000), val (1,003), and sealed test (3,080) JSONL files
python src/prepare_data.py

# 3. Run pre-training baselines (TF-IDF + Base Qwen zero-shot on 500 val)
python src/baseline.py

# 4. Run 1-epoch smoke test (2,000 examples) first, then full 3-epoch training
python src/train.py --smoke
python src/train.py

# 5. Run single final evaluation on sealed test set
python src/evaluate.py

# 6. Start local FastAPI + HTML demo
uvicorn src.app:app --host 127.0.0.1 --port 8000
```

---

## Limitations

1. **Narrow domain:** Only classifies the 77 Banking77 intents; out-of-domain queries are forced into one of the 77 labels or fail validation.
2. **Not a chatbot:** Outputs a single intent string, not conversational banking support.
3. **Confusable intents:** Even at `92.60%` accuracy (`7.40%` error rate on `test (3,080)`), closely related intents with subtle phrasing differences still get confused, and a small fraction of outputs fall outside the 77 canonical labels (`99.74%` valid-label rate, ~8 invalid of 3,080). In the first 10 saved errors from label-grouped `test.jsonl` (`outputs/failures.json`, not a random sample of all errors), 6 of 10 confuse `card_arrival` with `card_delivery_estimate`, alongside `card_payment_wrong_exchange_rate` vs. `card_payment_fee_charged`/`exchange_rate`, `card_arrival` vs. `lost_or_stolen_card`, and one invalid/OOV prediction (`exchange_rate` -> `exchange_timing`, which is not in `data/labels.json`).
4. **Small base model:** Tied to `Qwen3-0.6B` capacity and English-only short customer queries.
5. **Traditional baseline trade-off:** TF-IDF + Logistic Regression is much faster and often competitive on closed-set keyword classification; this project showcases *generative LLM LoRA adaptation*, not beating linear models at any cost.
