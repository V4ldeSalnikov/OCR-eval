# ScandiOCR

Evaluate OCR and vision-language models on printed and handwritten documents in Danish, Norwegian and Swedish.

[Leaderboard](https://v4ldesalnikov.github.io/OCR-eval/) · [Datasets](https://v4ldesalnikov.github.io/OCR-eval/datasets/) · [Methodology](https://v4ldesalnikov.github.io/OCR-eval/methodology/) · [Full prediction reports](https://github.com/V4ldeSalnikov/resultsScandiOCReval) · [Contributing](CONTRIBUTING.md)

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) (version 0.12.5 or newer), then:

```sh
git clone https://github.com/V4ldeSalnikov/OCR-eval.git
cd OCR-eval
uv sync --locked
```

This creates a virtual environment with Python 3.12 and the project dependencies. The provided environment supports Windows and Linux on x86-64. An NVIDIA GPU is recommended for local models.

## Run an evaluation

Each command evaluates one model on one dataset. For example, recognise 100 Norwegian handwritten lines with TrOCR:

```sh
uv run main.py --model Sprakbanken/TrOCR-norhand-v3 --dataset norhand --task line-recognition --max-examples 100 --batch-size 1
```

Or transcribe 10 full Danish document pages with Qwen:

```sh
uv run main.py --model Qwen/Qwen2-VL-2B-Instruct --dataset oj4ocrmt-danish --task page-transcription --max-examples 10 --batch-size 1
```

Models and datasets are downloaded as needed on the first run.

For Pleias, use `PleIAs/Pleias-OCR` or `PleIAs/Pleias-OCR-Extended` for automatic
recognition on CPU. For cropped handwritten lines, `PleIAs/Pleias-OCR-Handwriting`
and `PleIAs/Pleias-OCR-Handwriting-LM` select the Latin handwriting reader directly.
The latter enables the Engram language model. Both are ScandiOCR configurations
of the same Extended checkpoint. The adapters load the bundled Python code and
weights from pinned Pleias revisions.

LightOnOCR supports lines and pages with `lightonai/LightOnOCR-2-1B`,
`lightonai/LightOnOCR-3-0.8B`, `lightonai/LightOnOCR-3-1B` and `lightonai/LightOnOCR-3-4B`.

- `--model`: the model to evaluate.
- `--dataset`: the dataset to use.
- `--task`: `line-recognition` for cropped text lines, or `page-transcription` for whole pages. The model and dataset must support the chosen task.
- `--max-examples`: how many examples to evaluate (default: 100).
- `--batch-size`: how many images to process together. Start with 1 to reduce memory use.

To see all available models, datasets and options:

```sh
uv run main.py --help
```

The [Danish Fraktur dataset](ocr_datasets/data/danish_fraktur/README.md) adds 20
historical printed pages from Danish Wikisource. Use `--dataset danish-fraktur`
with `--task page-transcription --max-examples 20`. [Initial results for five open models](https://v4ldesalnikov.github.io/OCR-eval/?benchmark=danish&sample=page-transcription%2Fdanish-fraktur&metric=cer)
are included in the Danish and Scandinavian OCR benchmarks.

Tesseract models also require [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html) and the relevant language data. Hosted models require the provider's API credentials.

## Results

After evaluation, scores are printed in the terminal and a timestamped JSON report is saved in `runs/`. Each report contains the reference text, model prediction, and character and word error rates (CER/WER) for every example, plus scores for the whole evaluation. Lower error rates are better.

On Danish and Swedish Fraktur, scoring treats long s (`ſ`) as `s` in both the
reference and prediction. Reports preserve the original text.

These commands use the first requested examples from the dataset. The published leaderboard uses fixed evaluation samples; see the [methodology](https://v4ldesalnikov.github.io/OCR-eval/methodology/#sampling) for details.

## Website

The leaderboard lives in [`website/`](website/README.md) and deploys from this repository.
Full prediction reports for all models are published in [resultsScandiOCReval](https://github.com/V4ldeSalnikov/resultsScandiOCReval).
