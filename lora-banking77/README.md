# Banking77 · model and application

[ZeroGPU demo (no download)](https://huggingface.co/spaces/hrushikesh2006/banking77-intent-classifier) · [In-browser demo (~416 MB once, no quota)](https://huggingface.co/spaces/hrushikesh2006/banking77-demo) · [Project overview](../README.md) · [Training and tests](docs/TESTING.md) · [Architecture](docs/ARCHITECTURE.md) · [Results](outputs/results.json)

The checked-in adapter is ready for inference. From this directory, with the repository environment activated, run

```bash
python -m uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Open [the playground](http://127.0.0.1:8000/) or [the API reference](http://127.0.0.1:8000/docs). The first launch downloads [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B). The app loads the vocabulary from [labels.json](data/labels.json) and attaches [the trained adapter](outputs/adapter) to that base.

![Banking77 in light mode](../media/light.png)

The [validation report](outputs/validation.json) covers 1,003 rows. The [saved errors](outputs/failures.json) are the first ten mistakes in dataset order. Use validation for development. The released run has completed its single test evaluation.
