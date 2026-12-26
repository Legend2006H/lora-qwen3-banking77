# LoRA Fine-Tune Qwen3-0.6B on Banking77 — Problem Statement (In Detail)

> Historical design notes. For current results, commands and release behavior, see the [project README](README.md).


## 1. Problem Statement

A base language model cannot do a narrow classification job reliably, even if it understands English well.

Ask Qwen3-0.6B — a small, general-purpose model — to classify a banking query into one of 77 intents, and it fails in three specific ways:

1. **It invents labels.** It replies with `lost_card` or `my card is missing` instead of the exact label `card_lost`. The meaning is close, but the label is not in the list, so it is wrong.
2. **It writes sentences instead of labels.** Instead of one intent name, it explains itself. Any system expecting a clean label breaks.
3. **It confuses similar intents.** `card_arrival` vs `activate_my_card`, `transfer_failed` vs `transfer_not_received` — to an untrained model, these look almost the same.

The base model scores **under 20%** on this task. That is the problem.

**The project is to fix that — by fine-tuning the model yourself with LoRA — and to prove the fix with honest numbers.**

## 2. Background — why this problem matters

Most student AI projects only call a model through an API. They never train one.

That leaves a gap in a resume: you can build a RAG app, but can you train a model? Can you prepare data, configure a fine-tune, run it on your own GPU, evaluate it honestly, and serve the result?

Banking77 is chosen because it makes that gap visible:

- It is a real, labelled dataset — 13,083 English banking queries, 77 intents.
- It is hard for a generative model, but learnable. A small model can go from under 20% to 55–70% with the right training.
- It is small enough to train on a single RTX 5060 in 1–2 hours, so you can actually do it yourself instead of just reading about it.

## 3. The problem, broken down

### 3.1 The task
Classify a short banking query into exactly one of 77 intents.

Input: plain English, e.g. "my card was lost"
Output: exactly one intent name, e.g. `card_lost` — nothing else.

### 3.2 Why the base model fails
Qwen3-0.6B was trained on general text, not on Banking77's exact 77 labels. It has never been taught:
- what the 77 labels are,
- that it must reply with only a label,
- how to distinguish confusable labels.

So it guesses, invents, and explains — all the behaviours a classifier must not have.

### 3.3 Why a simple classifier is not the answer
A TF-IDF + Logistic Regression model can already score 80%+ on Banking77. That is a useful baseline, but it is not the point.

The point is to teach a **language model** to do it — because that is the skill used in real AI engineering jobs: taking a base LLM and adapting it to a specific task, with limited data and limited compute.

The LoRA result is judged against the base LLM, not against TF-IDF. The win is base vs fine-tuned, not beating a different kind of model.

## 4. What we are building

A fine-tuned classifier, built by you, with proof:

1. **A LoRA adapter** — a tiny trainable add-on (~10M parameters) on top of the frozen Qwen3-0.6B base model. The base weights never change. Only the adapter learns.
2. **A working model** — type a banking query, get back exactly one intent name.
3. **A FastAPI demo** — a local API + tiny web page: type a query → get the intent back.
4. **Honest proof** — a results table comparing base model vs fine-tuned model vs TF-IDF baseline, on the real test set, once, at the end.

## 5. How LoRA solves it

LoRA (Low-Rank Adaptation) freezes the base model and trains only a small adapter injected into its attention and MLP layers.

- **Frozen:** all 0.6B weights of Qwen3. General English knowledge stays intact.
- **Trained:** the adapter, at rank 16, alpha 32, dropout 0.05. About 1–2% of the model size.
- **Taught:** the exact output format. Every training example is a chat — system instruction + user query + assistant reply which is just the intent name.
- **Loss only on the answer:** the model is scored only on getting the intent right, not on reproducing the prompt. That is what makes it learn the labels instead of memorising prompts.

After training, the adapter is saved separately. Load it on top of the base model, and the same model that used to invent labels now replies with clean intent names.

## 6. Data

- **Dataset:** Banking77, `PolyAI/banking77` on Hugging Face
- **Total:** 13,083 queries, 77 intents
- **Train:** 10,003
- **Test:** 3,080

Split used for this project:
- **Train — 9,000:** the model learns from these
- **Validation — 1,003:** used to make decisions while training
- **Test — 3,080:** sealed. Touched once, at the end, for the final number. Never used to tune the model.

Each example is formatted as Qwen chat format:

```json
{
  "messages": [
    {"role": "system", "content": "Classify the banking query into exactly one of these 77 intents. Reply with only the intent name."},
    {"role": "user", "content": "my card was lost"},
    {"role": "assistant", "content": "card_lost"}
  ]
}
```

## 7. Objectives

1. Record honest baselines **before** training: base Qwen3-0.6B zero-shot accuracy + valid-label rate, and a TF-IDF baseline.
2. Fine-tune Qwen3-0.6B with LoRA (r=16, alpha=32, LR 2e-4, bf16, 3 epochs) on 9,000 examples.
3. Evaluate base vs fine-tuned on the full 3,080 test set: accuracy, macro-F1, valid-label rate.
4. Ship a FastAPI demo that serves the fine-tuned model locally on the RTX 5060.
5. Write it up honestly: method, config, results table, failure examples, limitations.

## 8. Success criteria

Done when all of these are true:

- Baselines are recorded before training, not after.
- A LoRA adapter trained by you exists and is saved.
- Final test accuracy is **55–70%** — a real result, not a fake 90%. The public 1-epoch reference is 47.79%.
- Valid-label rate is high — the model replies with a real intent name, not an invented one.
- A FastAPI demo runs locally: type a query → get an intent back.
- A README + GitHub repo exist with the honest results table.

## 9. What success does NOT look like

- 90–95% accuracy from a generative 0.6B model. That almost always means test data leaked into training, or a classifier head is being reported as an LLM result.
- Copying someone else's adapter and reporting it as yours. The public adapter exists only to sanity-check your evaluation script.
- Tuning on the test set to chase a higher number. Val is for decisions, test is once at the end.
- A demo that only works on the training examples. The test is on unseen queries.

## 10. Tech stack

Qwen3-0.6B · LoRA (PEFT) · TRL SFTTrainer · Banking77 · PyTorch · FastAPI · RTX 5060 (8GB VRAM)

## 11. Limitations

- It only knows 77 banking intents. Anything outside banking, it will still force one of the 77.
- It is a classifier, not a chatbot. It cannot answer questions or explain anything.
- 55–70% accuracy means roughly 1 in 3 queries will still be wrong, mostly on confusable intents.
- The adapter only works with Qwen3-0.6B. It does not transfer to another base model.
- It was trained on short English banking queries. Long, noisy, or non-English queries will do worse.

These limitations go in the README. Naming them is what makes the project credible.

## 12. Why this matters for you

Your resume is all API + RAG apps. This is the one project that proves you can **train** a model, not just call one — and that you can evaluate it honestly, which is what interviewers actually test for.
