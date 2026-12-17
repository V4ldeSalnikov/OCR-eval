# Contributing to ScandiOCR

## Working locally

Follow the [installation instructions](README.md#installation). Run the commands below from the repository root.

## Adding a dataset to the benchmark

To evaluate a new dataset on an existing task, write a Python loader and register it. ScandiOCR runs the model and scores its predictions.

```text
ocr_datasets/
├── datasets/demo_lines.py   # Create the loader
└── dataset_registry.py      # Register it
```

### Choose a dataset class

| Your data | Python class | Task | Example |
| --- | --- | --- | --- |
| Cropped lines | `LineDatasetSource` | `line-recognition` | [NorHand](ocr_datasets/datasets/norhand.py) |
| Full pages | `PageDatasetSource` | `page-transcription` | [Danish Fraktur](ocr_datasets/datasets/danish_fraktur.py) |
| Pages with line boxes and transcriptions | `LineAnnotatedPageDatasetSource` | Both | [Modern Danish](ocr_datasets/datasets/modern_danish_handwriting.py) |

### Write the loader

This example uses [Danish typewritten lines](ocr_datasets/datasets/danish_typewritten.py). Create `ocr_datasets/datasets/demo_lines.py` and adapt the names, language, source, split and columns to your dataset.

```python
from datasets import load_dataset

from ocr_datasets.dataset_interface import LineDatasetSource, LineSample


class DemoLines(LineDatasetSource):
    id = "demo-lines"
    languages = ["da"]

    def load_lines(self):
        source = "V4ldeLund/ehri-danish-typewritten-lines"
        for row in load_dataset(source, split="test", streaming=True):
            yield LineSample(
                name=f"demo-{row['id']}",
                image=row["image"],
                text=row["text"],
                metadata={"source": source, "split": "test", "lang": "da"},
            )
```

Give each image a stable, unique name and its reference transcription. For pages, implement `load_documents()` and yield [`OCRDocument` objects](ocr_datasets/dataset_interface.py) containing one `PageAnnotation` per page.

### Register the dataset

Add the import and function to [`ocr_datasets/dataset_registry.py`](ocr_datasets/dataset_registry.py).

```python
from ocr_datasets.datasets.demo_lines import DemoLines


def create_demo_lines_dataset() -> OCRDatasetSource:
    return DemoLines()
```

Add `"demo-lines": create_demo_lines_dataset,` inside `DATASET_REGISTRY`. The key becomes the `--dataset` value.

## Testing the dataset

Run a small evaluation on CPU.

```sh
uv run main.py --model PleIAs/Pleias-OCR --dataset demo-lines --task line-recognition --max-examples 2 --batch-size 1
```

Open the new JSON report in `runs/`. Check that both examples have a reference, a prediction and character and word error rates.

If Windows reports a symlink error, run `$env:HF_HUB_DISABLE_SYMLINKS = "1"` in PowerShell and retry.

## Submitting a pull request

- [ ] Link the source and licence. Describe the documents, language and evaluation split.
- [ ] Check a few transcriptions against the images and describe any filtering.
- [ ] Include the command you ran. Leave out local reports and credentials.
