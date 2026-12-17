# Model guide

Run the commands below from the repository root after [installation](../README.md#installation).

## OpenRouter

Set `OPENROUTER_API_KEY` in your environment and pass the exact [model ID](openrouter_catalog.py) to `--model`. Each image goes to the provider and may incur a charge.

```sh
uv run main.py --model qwen/qwen4-max --dataset norhand --task line-recognition --max-examples 2
```

## Reproduce a leaderboard result

By default, the CLI takes the first examples from the dataset. To match a published run, download its JSON from the [results repository](https://github.com/V4ldeSalnikov/resultsScandiOCReval/tree/main/reports) and pass it to `--match-samples-from`. ScandiOCR verifies the images and reference texts before running the model in report order.

For example, save [Qwen4 Max on Danish Fraktur](https://raw.githubusercontent.com/V4ldeSalnikov/resultsScandiOCReval/main/reports/qwen--qwen4-max/page-transcription/danish-fraktur.json) as `danish-fraktur.json`. Set `--max-examples` to the report's `selected_samples` to run the full task.

```sh
uv run main.py --model qwen/qwen4-max --task page-transcription --dataset danish-fraktur --match-samples-from danish-fraktur.json --max-examples 20 --batch-size 1
```

Hosted models and providers can change between runs.

- **Gemini 4 Neon** reuses the recorded provider order for published samples. New samples use Google AI Studio and its Flex endpoint.
- **GPT-6.1 Sol** used `openai/gpt-6.1-sol` through OpenRouter for [Danish Fraktur](../ocr_datasets/data/danish_fraktur/README.md). The other eleven tasks used `OpenAI/gpt-6.1-sol` directly with `OPENAI_API_KEY`. The two IDs are case-sensitive.

On Danish and Swedish Fraktur, scoring treats long s (`ſ`) as `s`. Reports preserve the original text.

## Pleias

All four configurations run on CPU and use pinned model revisions.

| Model ID | Recognition |
| --- | --- |
| `PleIAs/Pleias-OCR` | Automatic |
| `PleIAs/Pleias-OCR-Extended` | Automatic with the Extended checkpoint |
| `PleIAs/Pleias-OCR-Handwriting` | Cropped handwritten lines with the Extended Latin reader |
| `PleIAs/Pleias-OCR-Handwriting-LM` | Same reader with the Engram language model |

## LightOnOCR

These models support both `line-recognition` and `page-transcription`.

- `lightonai/LightOnOCR-2-1B`
- `lightonai/LightOnOCR-3-0.8B`
- `lightonai/LightOnOCR-3-1B`
- `lightonai/LightOnOCR-3-4B`

## Small OCR models

All eight models support lines and pages. Add the options in the second column between `uv run` and `main.py`. The two batch sizes are the published settings for lines and pages, respectively.

| Model ID | Additional uv options | Device | Batch sizes |
| --- | --- | --- | --- |
| `datalab-to/indra-ocr` | `--with indra-ocr==1.2.0` | CPU | 1 / 1 |
| `llamaindex/OCRia-nano-1.0` | `--with liteparse==2.22.0` | CPU | 1 / 1 |
| `llamaindex/OCRia-nano-1.5` | `--with liteparse==2.24.0` | CPU | 1 / 1 |
| `ibm-granite/granite-docling-v2-500m` | `--with transformers==5.25.0` | CUDA | 24 / 6 |
| `PaddlePaddle/PaddleOCR-VL-1.8` | `--with transformers==5.25.0` | CUDA | 24 / 6 |
| `Yesianrohn/OpenOCRv2-CTC` | None | CUDA | 32 / 1 |
| `Yesianrohn/OpenOCRv2-AR` | None | CUDA | 32 / 1 |
| `nvidia/nemotron-ocr-v2` | `--with shapely==2.2.0 --with ninja==1.13.2 --with setuptools==80.9.0` | CUDA | 8 / 2 |

```sh
uv run --with liteparse==2.24.0 main.py --model llamaindex/OCRia-nano-1.5 --dataset danish-fraktur --task page-transcription --max-examples 1 --batch-size 1
```

OpenOCRv2 and Nemotron load code from pinned Hugging Face revisions. Nemotron compiles a native extension on first use. Install a matching CUDA toolkit and C++ compiler. On Windows, run from the x64 Native Tools Command Prompt for Visual Studio. Set `MAX_JOBS=2` to limit compiler memory use.

The published GPU runs used different environments. Check the report for the exact library versions. In particular, Nemotron and OpenOCRv2 used PyTorch 2.9.1 with CUDA 12.8.

## Tesseract

Install [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html) and the language data for the model you select.
