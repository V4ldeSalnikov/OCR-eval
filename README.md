# ScandiOCR

Evaluate OCR and vision-language models on printed and handwritten documents in Danish, Norwegian and Swedish.

[Leaderboard](https://v4ldesalnikov.github.io/OCR-eval/) · [Datasets](https://v4ldesalnikov.github.io/OCR-eval/datasets/) · [Methodology](https://v4ldesalnikov.github.io/OCR-eval/methodology/) · [Full prediction reports](https://github.com/V4ldeSalnikov/resultsScandiOCReval) · [Contributing](CONTRIBUTING.md)

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.12.5 or newer on Windows or Linux (x86-64).

```sh
git clone https://github.com/V4ldeSalnikov/OCR-eval.git
cd OCR-eval
uv sync --locked
```

## Run an evaluation

Evaluate TrOCR on 10 lines of Norwegian handwriting.

```sh
uv run main.py --model Sprakbanken/TrOCR-norhand-v3 --dataset norhand --task line-recognition --max-examples 10
```

ScandiOCR prints character and word error rates and saves predictions and reference texts in `runs/`.

Run `uv run main.py --help` to list models, datasets and options. See the [model guide](models/README.md) for setup and how to reproduce a leaderboard result.
