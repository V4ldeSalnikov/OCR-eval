# ScandiOCR

Evaluate OCR and vision-language models on printed and handwritten documents in Danish, Norwegian and Swedish.

[Leaderboard](https://v4ldesalnikov.github.io/OCR-eval/) · [Datasets](https://v4ldesalnikov.github.io/OCR-eval/datasets/) · [Methodology](https://v4ldesalnikov.github.io/OCR-eval/methodology/) · [Full prediction reports](https://github.com/V4ldeSalnikov/resultsScandiOCReval)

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
- `--match-samples-from REPORT.json` selects the same examples as a published ScandiOCR report.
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

## OpenRouter

Set `OPENROUTER_API_KEY` in your environment. Use the exact [OpenRouter model ID](models/openrouter_catalog.py) with `--model`. Each image is sent to the provider and may incur a charge.

```sh
uv run main.py --model qwen/qwen4-max --dataset norhand --task line-recognition --max-examples 2 --batch-size 1
```

To rerun a published evaluation, download its JSON from [the results repository](https://github.com/V4ldeSalnikov/resultsScandiOCReval/tree/main/reports). For the example below, save [Qwen4 Max on Danish Fraktur](https://raw.githubusercontent.com/V4ldeSalnikov/resultsScandiOCReval/main/reports/qwen--qwen4-max/page-transcription/danish-fraktur.json) as `danish-fraktur.json`.

```sh
uv run main.py --model qwen/qwen4-max --task page-transcription --dataset danish-fraktur --match-samples-from danish-fraktur.json --max-examples 20 --batch-size 1
```

With `--match-samples-from`, ScandiOCR checks the images and reference texts against the report, then runs the model on those examples in the same order. Set `--max-examples` to the report's `selected_samples` for the whole task. Scores can change as hosted models and providers change.

- **Gemini 4 Neon** reuses the recorded provider order for published samples. New samples use Google AI Studio and its Flex endpoint.
- **GPT-6.1 Sol** used `openai/gpt-6.1-sol` through OpenRouter for Danish Fraktur. The other eleven tasks used `OpenAI/gpt-6.1-sol` directly with `OPENAI_API_KEY`. The two IDs are case-sensitive.

## Results

After evaluation, scores are printed in the terminal and a timestamped JSON report is saved in `runs/`. Each report contains the reference text, model prediction, and character and word error rates (CER/WER) for every example, plus scores for the whole evaluation. Lower error rates are better.

On Danish and Swedish Fraktur, scoring treats long s (`ſ`) as `s` in both the
reference and prediction. Reports preserve the original text.

By default, the CLI takes the first examples from the dataset. The [methodology](https://v4ldesalnikov.github.io/OCR-eval/methodology/#sampling) describes how the leaderboard samples were selected.

## Website

The leaderboard lives in [`website/`](website/README.md) and deploys from this repository.
Full prediction reports for all models are published in [resultsScandiOCReval](https://github.com/V4ldeSalnikov/resultsScandiOCReval).
