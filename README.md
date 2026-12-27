<p align="center"><img src="lora-banking77/web/mark.svg" width="58" alt=""></p>

<h1 align="center">Banking77</h1>

<p align="center"><strong>One banking message in. One intent label out.</strong><br>
A local Qwen3-0.6B classifier with a trained LoRA adapter, a browser playground and a FastAPI endpoint.</p>

<p align="center">
  <a href="https://huggingface.co/spaces/hrushikesh2006/banking77-intent-classifier"><img alt="Try WITHOUT download" src="https://img.shields.io/badge/Try_WITHOUT_download-No_install-2563eb?style=for-the-badge"></a>
  <a href="https://huggingface.co/spaces/hrushikesh2006/banking77-demo"><img alt="Try WITH download" src="https://img.shields.io/badge/Try_WITH_download-416_MB_once-0f766e?style=for-the-badge"></a>
  <a href="https://huggingface.co/hrushikesh2006/banking77-qwen3-0.6b-lora-onnx"><img alt="ONNX q4 Model" src="https://img.shields.io/badge/ONNX%20q4-Model-4f46e5?style=for-the-badge"></a>
</p>

<p align="center">
  <strong>Without download:</strong> <a href="https://huggingface.co/spaces/hrushikesh2006/banking77-intent-classifier">open the ZeroGPU demo</a> — runs on a server GPU, nothing to install (Hugging Face login/quota may apply).<br>
  <strong>With download:</strong> <a href="https://huggingface.co/spaces/hrushikesh2006/banking77-demo">open the in-browser demo</a> — ~416 MB one-time download, then unlimited use with no login, private in your browser.
</p>

<p align="center">
  <a href="https://github.com/Legend2006H/lora-qwen3-banking77/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/Legend2006H/lora-qwen3-banking77/actions/workflows/tests.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-yellow.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-blue.svg">
</p>

<p align="center">
  <a href="#live-demos">Live demos</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#api">API</a> &nbsp;·&nbsp;
  <a href="lora-banking77/docs/TESTING.md">Training guide</a> &nbsp;·&nbsp;
  <a href="lora-banking77/docs/ARCHITECTURE.md">Architecture</a>
</p>

![A live prediction in the Banking77 playground. The model maps a message about a missing debit card to lost_or_stolen_card.](media/playground.png)

**92.60% test accuracy** across 3,080 messages · **0.9271 macro F1** · **77 intents** · **38.55 MiB adapter**

Type a message, press **Ctrl + Enter** or **⌘ + Enter**, and copy the exact label or JSON response. The intent library has a searchable example for every label. The evaluation view shows where the model makes mistakes.

[Light theme](media/light.png) · [Mobile layout](media/mobile.png) · [Evaluation screen](media/report.png) · [Model weights](lora-banking77/outputs/adapter)

## Live demos

Choose whichever hosted Hugging Face Space fits best. Both include the playground, intent library and evaluation report.

| Demo | Runtime | Download | Login / quota | Best for |
| :--- | :--- | :--- | :--- | :--- |
| **[ZeroGPU Space](https://huggingface.co/spaces/hrushikesh2006/banking77-intent-classifier)** | Server GPU (BF16) | **None** | HF login recommended (ZeroGPU quota applies) | Instant load & full BF16 accuracy |
| **[In-browser Space](https://huggingface.co/spaces/hrushikesh2006/banking77-demo)** | WebGPU / WASM (q4 ONNX) | **~416 MB once** (cached locally) | **None — free & unlimited** | Anyone, with zero quota errors |

**Direct links:**
- ZeroGPU app: [open app](https://hrushikesh2006-banking77-intent-classifier.hf.space) · [API docs](https://hrushikesh2006-banking77-intent-classifier.hf.space/docs)
- In-browser app: [open app](https://hrushikesh2006-banking77-demo.static.hf.space) · [quantized q4 ONNX model](https://huggingface.co/hrushikesh2006/banking77-qwen3-0.6b-lora-onnx)

> The 4-bit quantized ONNX export (`model_q4.onnx`, 404.8 MB) scored **70/77 (90.9%) exact match** and **75/77 (97.4%) valid labels** across the 77 example intents. Messages stay private in your browser after the one-time download.

## Quick start

The repository includes the trained adapter and label vocabulary. The first launch downloads the [pinned Qwen base model](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) and tokenizer. Subsequent runs can use the local cache. No frontend build or training step is required.

### Windows · existing environment

From the repository root in PowerShell, run

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.app:app --app-dir lora-banking77 --host 127.0.0.1 --port 8000
```

### Fresh installation · NVIDIA GPU

Install [uv](https://docs.astral.sh/uv/) and Git. The lockfile uses CUDA 12.8 wheels for Windows and Linux.

```bash
git clone https://github.com/Legend2006H/lora-qwen3-banking77.git banking77
cd banking77
uv sync --locked --python 3.12
uv run --locked python -m uvicorn src.app:app --app-dir lora-banking77 --host 127.0.0.1 --port 8000
```

<details>
<summary><strong>CPU installation with pip</strong></summary>

Use Python 3.12 in an activated virtual environment. From the repository root on Windows or Linux, run

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r lora-banking77/requirements.txt
python -m uvicorn src.app:app --app-dir lora-banking77 --host 127.0.0.1 --port 8000
```

CPU inference uses FP32 and can take longer. The app disables optional Hub kernels so a separate Triton installation is unnecessary.

</details>

Open [the playground](http://127.0.0.1:8000/). The initial example runs a real prediction. If the model is unavailable, check [health](http://127.0.0.1:8000/health) and the terminal log. [Troubleshooting](lora-banking77/docs/TESTING.md#troubleshooting) covers startup, downloads and busy requests.

## Results

| Model | Split | Accuracy | Macro F1 | Valid labels |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B + LoRA** | **Test · 3,080** | **92.60%** | **0.9271** | **99.74%** |
| Base Qwen3-0.6B | Test · 3,080 | 0.00% | 0.0000 | 0.00% |
| Qwen3-0.6B + LoRA | Validation · 1,003 | 90.33% | 0.9036 | 99.80% |
| TF-IDF + logistic regression | Validation · 1,003 | 88.93% | 0.8848 | 100.00% |
| Base Qwen3-0.6B | Validation · 500 | 0.00% | 0.0000 | 0.00% |

**On the same 1,003 validation messages**, LoRA got 906 right and exceeded the linear baseline by 1.40 percentage points. The linear baseline was only measured on validation.

**Why did the base model score zero?** The [original prompt](lora-banking77/src/utils.py) asks for one of 77 intents without listing their names. The base model generated strings like `banking` that do not match any canonical label. This comparison measures the ability to emit the exact vocabulary with that prompt. A prompt listing the labels would be a different experiment.

**Where does it struggle?** The model predicted `card_delivery_estimate` for three validation messages labeled `card_arrival`. It also confused three pending top ups with failed ones. Inputs outside English banking support can still return a plausible label.

[Recorded scores](lora-banking77/outputs/results.json) · [Per-intent validation metrics](lora-banking77/outputs/validation.json) · [First ten test errors in dataset order](lora-banking77/outputs/failures.json)

## Training

![Training loss over 1,689 steps and validation loss after each epoch. Epoch two has the lowest validation loss.](media/loss.png)

Training ran for three epochs. **Epoch 2, step 1,126** had the lowest validation loss, 0.06282. The released adapter matches that checkpoint byte for byte. [Download the loss history](lora-banking77/outputs/loss.csv).

| Setting | Published run |
| --- | --- |
| Training data | 9,000 train · 1,003 validation · stratified split · seed 42 |
| Adapter | 10,092,544 parameters · rank 16 · alpha 32 · dropout 0.05 |
| Projections | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Optimization | BF16 · fused AdamW · 2e-4 cosine · 3% warmup · effective batch 16 |
| Objective | Assistant completion only · 256 tokens · gradient checkpointing |
| Decoding | Thinking disabled · greedy · up to 20 new tokens |

Use the [training guide](lora-banking77/docs/TESTING.md) to create a separate run. Smoke runs have isolated outputs. The published test split has already been evaluated.

## API

Try [interactive API docs](http://127.0.0.1:8000/docs) or run this in a second terminal.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"I lost my debit card on the train."}'
```

```json
{"intent":"lost_or_stolen_card","valid":true}
```

`valid` indicates vocabulary membership. A valid label can still be incorrect. The model classifies messages and cannot perform account actions.

| Route | Purpose |
| --- | --- |
| `POST /predict` | Classify one message of up to 500 characters |
| `GET /health` | Check model readiness and label count |
| `GET /intents` | List exact label strings |
| `GET /report` | Read the published test and validation metrics |

## Verification

From an activated environment, run `python -m pytest` for offline checks and `python -m pytest -m integration` to load the real tokenizer and adapter. [GitHub Actions](.github/workflows/tests.yml) checks formatting, JavaScript syntax and the offline suite.

## Credits

[Banking77](https://huggingface.co/datasets/PolyAI/banking77) by PolyAI, from [Casanueva et al.](https://arxiv.org/abs/2003.04807), is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project includes CSV copies, a stratified development split procedure and derived metrics. The trained adapter uses [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) with PEFT and TRL.

[Geist](lora-banking77/web/fonts/geist-OFL.txt) · [IBM Plex Mono](lora-banking77/web/fonts/ibm-plex-mono-OFL.txt) · [Icon credits](lora-banking77/web/icons-LICENSE.txt) · [Visual assets](media/README.md)

---

Built by [Hrushikesh Sarode](https://github.com/Legend2006H) · B.Tech CSE (AI/ML), CSMU Panvel · [LinkedIn](https://www.linkedin.com/in/hrushikesh-sarode-a00963240/)

Code is [MIT licensed](LICENSE). Banking77 data remains CC BY 4.0 (see Credits above).
