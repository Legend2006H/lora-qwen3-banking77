# Testing & Verification Guide

## 1. Automated CPU Test Suite (`pytest`)
Run the fast, offline CPU test suite from the repository root (`/mnt/c/Users/hrush/OneDrive/Desktop/LoRA`):
```bash
pytest
```
(`pyproject.toml` configures `testpaths = ["tests"]` and `addopts = "-q"`.)

### Mocked Model Strategy
All automated tests run on CPU with **zero GPU usage** and **zero Hugging Face Hub downloads**:
- Tokenizers and causal LMs are replaced with lightweight `MagicMock` objects (or deterministic fake tensors) that implement `apply_chat_template`, `generate`, and `decode`.
- `monkeypatch` redirects `DATA_DIR`, `OUTPUTS_DIR`, `ADAPTER_DIR`, `CHECKPOINTS_DIR`, and `LABELS_PATH` to `tmp_path` fixtures so real `data/` and `outputs/` are never touched.
- `src/app.py` is tested via `fastapi.testclient.TestClient` with `app_module.state` populated by mocked weights (or left unloaded for 503/health-unavailable checks).

### Test Module Coverage (`../tests/`)
| File | What It Covers |
| --- | --- |
| `tests/conftest.py` | Adds `lora-banking77/src` to `sys.path` and provides `sample_labels`, `sample_jsonl_dir`, and synthetic CSV/tmp_path fixtures. |
| `tests/test_prepare_data.py` | Chat formatting (`prompt`/`completion` with `enable_thinking=False`), label mapping, stratified split sizes with zero train/val/test overlap, and `--local-csv` loading on synthetic CSVs. |
| `tests/test_baseline_and_eval.py` | `utils.clean_prediction()` edge cases (`<think>` stripping, quotes, multiline), TF-IDF + LogisticRegression baseline on synthetic data, and `evaluate.py` Accuracy/Macro-F1/Valid-Label Rate + `outputs/failures.json` generation using mocked model/tokenizer. |
| `tests/test_train.py` | Enforces the `outputs/results.json` baseline gate in `train.py` and verifies locked LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, 7 target modules) and `SFTConfig` hyperparameters (`3` epochs or `1` with `--smoke`, `lr=2e-4`, `cosine`, `warmup_ratio=0.03`, `max_length=256`, `bf16=True`, `adamw_torch_fused`). |
| `tests/test_app.py` | FastAPI `GET /` (HTML), `GET /health` (`ok` vs `unavailable`), and `POST /predict` (valid query, `422` on empty text, `503` when model/adapter unloaded) via `TestClient`. |

---

## 2. Manual 4-Step GPU Gate Check (Run Before Day 3 Smoke Run)
Run these 4 checks on your laptop to verify CUDA, VRAM, model access, and data integrity before spending GPU time:

1. **GPU & `bf16` check:** Confirm `torch.cuda.is_available()` is `True`, your RTX 5060 is detected, and `bf16` is supported.
2. **Model & tokenizer download check:** Confirm `Qwen/Qwen3-0.6B` loads, `pad_token` can be set to `eos_token`, and `enable_thinking=False` works.
3. **Data preparation check:** Run `python src/prepare_data.py` and verify `data/train.jsonl` (9,000), `data/val.jsonl` (1,003), and `data/test.jsonl` (3,080) exist with 77 unique intents.
4. **Baseline check:** Run `python src/baseline.py` and verify `outputs/results.json` is written with TF-IDF and Base Qwen3-0.6B zero-shot scores.

---

## 3. Smoke Run Pass Criteria (`python src/train.py --smoke`)
The smoke run trains for **1 epoch on 2,000 examples** and must pass all of the following:
- [ ] Completes without CUDA Out-Of-Memory (OOM) on 8GB VRAM.
- [ ] Training loss logs and trends downward across steps.
- [ ] `outputs/adapter/` is created and contains `adapter_model.safetensors` and `adapter_config.json`.
- [ ] Trainable parameters are ~1–2% of total model parameters (~10M trainable).

---

## 4. Final Evaluation Checklist (`python src/evaluate.py`)
- [ ] `outputs/results.json` (baselines) existed *before* full training ran.
- [ ] `data/test.jsonl` (3,080 rows) was never used during training or tuning.
- [ ] Both Base `Qwen3-0.6B` and `Qwen3-0.6B + LoRA` are evaluated with identical greedy decoding (`do_sample=False`, `max_new_tokens=20`).
- [ ] Metrics reported: **Accuracy**, **Macro-F1**, and **Valid-Label Rate** (exact match against the 77 canonical labels).
- [ ] 10 real failure examples from the test set are saved and inspected.
- [ ] `README.md` results table is updated with real measured numbers (no invented values).
