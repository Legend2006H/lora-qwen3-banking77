# AGENTS.md — Rules for Any AI Assistant Working on This Repo

1. **Do NOT change the locked configuration** unless the user explicitly asks:
   - Base model: `Qwen/Qwen3-0.6B`
   - LoRA: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`
   - Target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
   - Training: `3` epochs, LR `2e-4` cosine, `3%` warmup, batch `4`, grad-accum `4`, `max_len=256`, `bf16=True`, gradient checkpointing on, `adamw_torch_fused`
   - Tokenizer: `pad_token = eos_token`
   - Loss: assistant reply only (intent name)

2. **Experimental integrity is non-negotiable:**
   - Never train or tune on `data/test.jsonl` (3,080 rows). Use `data/val.jsonl` (1,003 rows) for all decisions; evaluate `data/test.jsonl` **once** at the end.
   - Never invent, estimate, or hardcode accuracy/F1 numbers in `README.md` or logs before running evaluation.
   - Never copy or load `WaseemGh98/waseem-bankassist-qwen3-lora` (or any third-party adapter) as this project's trained model. It may only be cited as an external reference.
   - Never use a sequence classification head (`AutoModelForSequenceClassification`) and report it as a generative LLM result.

3. **Learning-first code style:**
   - Keep scripts simple, readable, and free of over-engineering.
   - Write clear comments explaining **why** key lines exist, not just what they do.

4. **Repository & execution safety:**
   - Do not create a GitHub repo or run `git push` unless explicitly instructed.
   - Do not run long GPU training jobs without explicit user approval.
