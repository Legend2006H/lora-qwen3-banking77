# DESIGN.md — `lora-banking77`

> Historical design notes. For current results, commands and release behavior, see the [project README](../README.md).


## 1. Project Name & Purpose
- **Project Name:** `lora-banking77` — LoRA Fine-Tuning Qwen3-0.6B on Banking77
- **Purpose:** Showcase a self-contained, reproducible ML project that fine-tunes `Qwen/Qwen3-0.6B` with LoRA (`r=16`, `lora_alpha=32`, `bf16`) on `PolyAI/banking77` (77 fine-grained banking intents) to turn a weak zero-shot small language model (`<20%` expected accuracy) into a reliable generative intent classifier (`55–70%` target accuracy), backed by pre-registered baselines, a sealed 3,080-example test set, and a local FastAPI demo.

---

## 2. Target Audience
- **Recruiters & Hiring Managers:** Inspecting clean ML engineering, consumer-GPU fine-tuning (`8GB` VRAM), and strict evaluation hygiene.
- **ML Engineers / Users:** Exploring the 6-stage pipeline and testing banking queries against the local FastAPI demo.

---

## 3. Sections (In Order)
1. **Hero**
2. **About**
3. **Projects**
4. **Experience**
5. **Contact**

---

## 4. Real Content Per Section

### 1. Hero
- **Headline:** LoRA Fine-Tuning Qwen3-0.6B on Banking77
- **Subheadline:** Turning a 0.6B zero-shot language model into a 77-intent banking classifier on consumer 8GB VRAM—proven with pre-registered baselines and a sealed test set.
- **Key Specs:** `Qwen/Qwen3-0.6B` · `77` Banking Intents · `9,000` Train / `1,003` Val / `3,080` Sealed Test · Target `55–70%` vs `<20%` Zero-Shot *(test results left blank `___%` until final eval)*.
- **Live Example:** `"my card was lost"` → `lost_or_stolen_card`
- **CTAs:** Primary: `View Pipeline` · Secondary: `Local FastAPI Demo`

### 2. About
- **Problem:** Small language models like `Qwen3-0.6B` score below `20%` zero-shot on 77-way Banking77 classification because they invent label names, write conversational explanations, or confuse closely related intents (e.g., `card_arrival` vs. `card_delivery_estimate`).
- **Method & Hygiene:**
  - Deterministic stratified split (`seed=42`): `9,000` train / `1,003` val / `3,080` sealed test.
  - Qwen3 chat formatting (`enable_thinking=False`, `pad_token = eos_token`) with assistant-only loss masking (`prompt` + `completion`).
  - Pre-training baselines (TF-IDF + Logistic Regression and Base `Qwen3-0.6B` zero-shot on `500` val) recorded in `outputs/results.json` before training.
  - LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) across 7 attention + MLP modules in `bf16` for `3` epochs on an RTX 5060 (`8GB` VRAM).

### 3. Projects
The 6-stage `lora-banking77` pipeline:
1. **`src/prepare_data.py` — Data & Splits:** Loads `PolyAI/banking77` (`13,083` queries, `77` intents), creates `9,000 / 1,003 / 3,080` JSONL splits, and writes `data/labels.json`.
2. **`src/baseline.py` — Pre-Training Baselines:** Evaluates TF-IDF + Logistic Regression and Base `Qwen3-0.6B` zero-shot (`500` val, greedy decoding, `max_new_tokens=20`) into `outputs/results.json`.
3. **`src/train.py` — LoRA Fine-Tuning:** Runs `--smoke` (`2,000` rows, `1` epoch) or full `3`-epoch `TRL SFTTrainer` (`lr=2e-4` cosine, `3%` warmup, effective batch `16`, `max_length=256`, `bf16`, gradient checkpointing).
4. **`src/evaluate.py` — Sealed Evaluation:** Single-pass evaluation of Base vs. LoRA on the sealed `3,080` test set, reporting exact-match accuracy, macro-F1, valid-label rate, and `10` real failure examples in `outputs/failures.json`.
5. **`src/app.py` — Local FastAPI Demo:** Serves `GET /` (minimal HTML UI), `GET /health`, and `POST /predict` (`{"intent": "...", "valid": true}`) using the trained LoRA adapter.
6. **`tests/` — Offline CPU Test Suite:** `pytest` suite using `FastAPI TestClient` and mocked model/tokenizer to verify data splits, prompt masking, metrics, and API endpoints without GPU.

### 4. Experience
Engineering Decisions & Hardware Constraints (`docs/DECISIONS.md`, `docs/PRD.md`):
- **`ADR-001` — Base Model Choice:** Selected `Qwen/Qwen3-0.6B` (~1.2 GB in `bf16`) to fit comfortably inside `8GB` VRAM with room for gradients and optimizer states.
- **`ADR-002` — LoRA Capacity:** Configured `r=16`, `lora_alpha=32`, `lora_dropout=0.05` across all 7 linear modules (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
- **`ADR-003` & `ADR-004` — `bf16` Over `fp16` / QLoRA:** Used native `bf16` on RTX 5060 instead of `fp16` (avoids `GradScaler` overflow) or 4-bit QLoRA (avoids `bitsandbytes` overhead and quantization noise on a 0.6B model).
- **`ADR-005` — Assistant-Only Loss:** Masked system prompt and user query tokens (`-100`) so training loss applies strictly to the intent name reply.

### 5. Contact
- **Repository:** `https://github.com/Legend2006H/LORA-the-AUTOMATION-GOAT-OF-THE-AI.git`
- **Local Demo:** `uvicorn src.app:app --host 127.0.0.1 --port 8000`

---

## 5. Style
- **Theme:** Dark mode, high-contrast technical ML/engineering aesthetic.
- **Colours:**
  - Background: `#0B0F17`
  - Surface / Cards: `#131A26`
  - Border: `#232D3F`
  - Text Primary: `#F1F5F9`
  - Text Muted: `#94A3B8`
  - Primary Accent: `#3B82F6` (CTAs, active links/tags)
  - Secondary Accent: `#10B981` (valid intent output, LoRA highlights)
  - Warning Accent: `#F59E0B` (`<20%` zero-shot baseline, limitations)
- **Fonts:** `Inter` (headings and body) + `JetBrains Mono` (model IDs, hyperparameters, file paths, JSON/intent labels, CLI commands).
- **Spacing & Mood:** Max width `1120px`, `80px–96px` vertical section padding, `24px` grid gap, `16px–24px` card padding, `8px` border radius. Mood: crisp, honest, engineering-first.

---

## 6. Layout Per Section
- **Hero:** Asymmetric 2-column (`60%` left / `40%` right).
  - Left (**Big**): `48px` headline, concise subheadline, 2 CTA buttons (`#3B82F6` primary, `#232D3F` outline secondary).
  - Right (**Small**): Compact dark terminal/JSON card showing `"my card was lost"` → `lost_or_stolen_card` + locked config pills (`r=16`, `bf16`, `8GB VRAM`).
- **About:** 2-column (`45%` left / `55%` right).
  - Left (**Big**): Section title + `<20%` zero-shot vs. `55–70%` target comparison callout.
  - Right (**Medium**): Problem summary + 4-bullet method & evaluation hygiene list.
- **Projects:** Full-width section header (**Big**) above a `3×2` grid of **Small/Medium** uniform cards for the 6 pipeline stages (`src/prepare_data.py` to `tests/`), each showing monospace file path, title, and 1–2 line summary.
- **Experience:** Single-column vertical stack (`max-width: 800px`).
  - Left (`120px`, **Small**): Monospace ADR badge (`ADR-001`–`ADR-005`).
  - Right (**Medium**): Decision title + 1-line rationale.
- **Contact:** Compact horizontal banner (`1` row).
  - Left (**Big**): Short prompt (*Inspect the repository or run the local demo*).
  - Right (**Small**): GitHub repository link button + copyable `uvicorn` command.

---

## 7. What NOT to Do
- **No fake text:** Do not add Lorem Ipsum, fabricated accuracy/F1 numbers (keep unrun test metrics blank `___%` or labeled as targets), fake testimonials, or invented job history/emails.
- **No stock photos:** Do not use generic AI, robot, or office stock imagery or decorative 3D renders; rely strictly on typography, code/JSON blocks, and structured cards.
- **No extra sections:** Keep only the 5 sections in order (`Hero`, `About`, `Projects`, `Experience`, `Contact`)—no blog, pricing, FAQ, or testimonials.
