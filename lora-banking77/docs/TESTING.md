# Runbook

Use the [root setup guide](../../README.md) first. Run these commands from the repository root with the environment activated.

## Test the release

```bash
python -m pytest
python -m pytest -m integration
```

The default suite uses temporary files and mocked model calls. Integration checks use the real tokenizer, model and adapter. They can download the base if absent. Neither command scores the sealed test data.

## Reproduce a training run

Use a **new directory** for each experiment. The published artifacts in `lora-banking77/outputs` are protected. Set the variable in the same terminal for all steps, including serving that experiment.

PowerShell

```powershell
$env:BANKING77_OUTPUTS = "$PWD\runs\experiment-01"
```

Bash

```bash
export BANKING77_OUTPUTS="$PWD/runs/experiment-01"
```

Then run each step separately. Full training uses the GPU for an extended period.

```bash
python lora-banking77/src/prepare_data.py --local-csv
python lora-banking77/src/baseline.py
python lora-banking77/src/train.py --smoke
python lora-banking77/src/train.py
python lora-banking77/src/evaluate.py --validation
```

- Omit `--local-csv` to load the dataset from Hugging Face. Preparation creates local JSONL files and verifies the label vocabulary.
- Baselines must run before training. They use validation only and refuse to replace existing results.
- Smoke mode runs one epoch on up to 2,000 training and 250 validation rows in `smoke/`. The full run has separate `adapter/` and `checkpoints/` directories.
- Use validation for model decisions. Its report includes per-intent precision, recall, F1, support and confusion counts.

## Sealed evaluation

The published adapter has already been evaluated. For a new, finalized experiment only, the one-time command is `python lora-banking77/src/evaluate.py`. It writes a marker before reading test rows, then records per-row predictions, the first ten errors and aggregate scores. An interruption after opening the split leaves the marker in place. Inspect the saved artifacts before considering any recovery. A completed run refuses re-evaluation.

To return to the published adapter, open a fresh terminal or remove the session setting with `Remove-Item Env:BANKING77_OUTPUTS` in PowerShell or `unset BANKING77_OUTPUTS` in Bash.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| The page opens but inference is offline | Inspect `/health` and the Uvicorn startup log. Check the adapter files and availability of the base model. |
| Missing Triton | Start the updated app from the correct environment. It uses native PyTorch operations for inference. |
| Model download fails | Allow the initial base download. Set `HF_HUB_OFFLINE=1` only once the pinned snapshot is cached. |
| HTTP 422 | Send a nonempty message of up to 500 characters without chat template control tokens. |
| HTTP 429 | Wait for the previous prediction to finish before retrying. |
