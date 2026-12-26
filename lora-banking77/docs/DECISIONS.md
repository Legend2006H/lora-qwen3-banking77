# Architecture Decision Records (`DECISIONS.md`)

> Historical design notes. For current results, commands and release behavior, see the [project README](../../README.md).


## ADR-001: Why `Qwen/Qwen3-0.6B`?
- **Decision:** Use `Qwen/Qwen3-0.6B` as the base causal language model.
- **Why:** At 0.6B parameters (~1.2 GB in `bf16`), it fits easily inside 8GB VRAM with room for gradients, optimizer states, and activations—even without quantization. It also has strong chat formatting (`<|im_start|>...<|im_end|>`) and a weak zero-shot baseline (<20%) on 77-way Banking77, making the improvement from LoRA clear and honest.

## ADR-002: Why LoRA `r=16`, `alpha=32`, and All 7 Linear Modules?
- **Decision:** Use `r=16`, `lora_alpha=32` (`2 * r`), `lora_dropout=0.05`, targeting `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`.
- **Why:** `r=16` provides enough adapter capacity to learn 77 fine-grained intent boundaries without overfitting or blowing up VRAM. Targeting both attention (`q, k, v, o`) and MLP (`gate, up, down`) projections adapts how the model routes context and maps concepts to intent tokens.

## ADR-003: Why `bf16` Instead of `fp16` or `fp32`?
- **Decision:** Train and evaluate in `bfloat16` (`bf16=True`).
- **Why:** `fp32` would exceed 8GB VRAM during training. `fp16` has a narrow dynamic range and often requires loss scaling / overflows. `bf16` keeps the same exponent range as `fp32` (stable training without GradScaler) while halving memory vs. `fp32`, and RTX 5060 natively accelerates `bf16`.

## ADR-004: Why LoRA in `bf16` Instead of QLoRA (4-bit)?
- **Decision:** Use standard `bf16` LoRA rather than 4-bit `bitsandbytes` QLoRA.
- **Why:** On a 0.6B model, `bf16` weights take only ~1.2 GB of the 8 GB VRAM budget—so 4-bit quantization is unnecessary. Avoiding QLoRA also eliminates `bitsandbytes` Windows/CUDA setup friction and avoids quantization noise on a small model.

## ADR-005: Why Assistant-Only Loss (`prompt` + `completion`)?
- **Decision:** Mask system prompt and user query tokens so loss is computed only on the assistant's intent name reply.
- **Why:** The model should learn *which intent to output*, not waste capacity memorizing the fixed system prompt or predicting customer queries.
