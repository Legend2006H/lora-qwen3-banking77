# Product Requirements Document (PRD)

> Historical design notes. For current results, commands and release behavior, see the [project README](../../README.md).


## What We Are Building
A self-contained, reproducible machine learning project that fine-tunes `Qwen/Qwen3-0.6B` using LoRA on the `PolyAI/banking77` dataset (77 fine-grained banking customer support intents) and serves the resulting classifier through a local FastAPI web demo.

## Why We Are Building It
1. **Prove LoRA effectiveness end-to-end:** Demonstrate with honest, reproducible numbers that parameter-efficient fine-tuning transforms a tiny 0.6B language model from a weak zero-shot classifier (<20% accuracy) into a strong generative intent classifier (55–70% accuracy).
2. **Learn by building from scratch:** Every piece—data formatting, assistant-only loss masking, baseline benchmarking, LoRA training on consumer hardware (8GB VRAM), sealed-test evaluation, and serving—is transparent and understood line by line.
3. **Practice strict ML evaluation hygiene:** Prevent data leakage, record baselines before training, and never inflate results with synthetic numbers or copied adapters.

## Who It Is For
- **Primary user (Builder / Learner):** An ML engineer running training and evaluation locally on a Windows laptop with an NVIDIA RTX 5060 (8GB VRAM) and 16GB system RAM.
- **Secondary audience (Reviewers / Hiring Managers):** Anyone inspecting the repository to verify clean engineering, honest benchmarking, and practical consumer-GPU fine-tuning skills.

## Success Criteria
1. **Pre-training baselines recorded:** Both TF-IDF + Logistic Regression and Base `Qwen3-0.6B` zero-shot (500 validation examples) are measured and saved before any LoRA training begins.
2. **Hardware-safe training:** Full 3-epoch LoRA fine-tuning on 9,000 examples completes cleanly within 8GB VRAM and 16GB RAM without out-of-memory crashes.
3. **Target performance band:** Fine-tuned `Qwen3-0.6B + LoRA` achieves **55–70% accuracy** on the sealed 3,080-example test set (up from <20% base zero-shot), with high valid-label rate.
4. **Honest error analysis:** Final evaluation outputs real accuracy, macro-F1, valid-label rate, and 10 real failure examples from the test set.
5. **Working local demo:** FastAPI `POST /predict` and a minimal HTML page classify user banking queries locally using the trained LoRA adapter.
6. **Zero integrity violations:** Test set remains untouched until final evaluation; no third-party adapter is used as our result; no accuracy numbers are fabricated.
