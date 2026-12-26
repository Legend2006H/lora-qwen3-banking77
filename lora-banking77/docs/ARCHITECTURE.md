# From message to label

```mermaid
flowchart LR
    A[Browser or API client] -->|POST /predict| B[FastAPI]
    B --> C[Qwen chat template]
    C --> D[Qwen3-0.6B + LoRA]
    D --> E[Decode new tokens]
    E --> F{In the vocabulary?}
    F -->|yes| G[Intent and valid=true]
    F -->|no| H[Raw label and valid=false]
```

[app.py](../src/app.py) serves [the browser client](../web) and loads one model per worker. Run one worker on a single local GPU. A concurrent prediction gets HTTP 429 with a retry hint. The page keeps drafts in memory and persists only the theme. The API does not store submitted messages.

[runtime.py](../src/runtime.py) pins the base model and tokenizer, disables optional Hub kernels and chooses BF16 on supported CUDA hardware, FP16 on other CUDA devices or FP32 on CPU. Evaluation and serving share greedy decoding with a 20-token limit. [utils.py](../src/utils.py) removes thinking blocks and surrounding quotes, then takes the first nonempty line. Canonical labels retain case and punctuation.

## Training path

[Data preparation](../src/prepare_data.py) uses a stratified split with seed 42. The assistant completion contains the exact intent and end token. TRL masks the prompt during supervised fine-tuning. [Training](../src/train.py) saves the adapter with the lowest validation loss.

[Scoring](../src/scoring.py) counts an invalid generation as a miss and computes macro F1 over the 77 known labels. [Evaluation](../src/evaluate.py) scores the base before attaching the adapter to the same model. The final test command refuses completed runs. See [the runbook](TESTING.md) for a separate training directory.

The playground reads live responses from `/predict`. The evaluation page reads the published experiment from `/report`, even when an alternate adapter is active. The topics and example messages in [examples.json](../web/examples.json) help people explore labels and are independent of the evaluation data.
