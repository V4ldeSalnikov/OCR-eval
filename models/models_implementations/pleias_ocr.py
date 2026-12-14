"""Pleias' pinned ONNX pipelines for cropped lines and full pages."""

import importlib.util
from pathlib import Path
import sys

from huggingface_hub import snapshot_download
import numpy as np
from PIL import Image

from models.model_interface import OCRInput, OCRModel, OCROutput
from models.model_meta import ModelMeta


class _UTF8Path(Path):
    # The upstream engine reads its multilingual vocabularies with the OS locale.
    def read_text(self, encoding="utf-8", **kwargs):
        return super().read_text(encoding=encoding, **kwargs)


def _load_package(root: Path, revision: str):
    # Both repositories ship a package named pleias_ocr. Isolate their imports.
    name = f"_pleias_ocr_{revision}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, root / "pleias_ocr" / "__init__.py")
        package = importlib.util.module_from_spec(spec)
        sys.modules[name] = package
        pixel_limit = Image.MAX_IMAGE_PIXELS
        try:
            spec.loader.exec_module(package)
            package.engine.Path = package.math1d.Path = _UTF8Path
        except Exception:
            del sys.modules[name]
            raise
        finally:
            Image.MAX_IMAGE_PIXELS = pixel_limit
    return sys.modules[name]


class PleiasOCR(OCRModel):
    def __init__(self, model_id: str, task: str, revision: str, threads: int = 4,
                 model_dir: str | None = None, hw_engram_lru: int = 6):
        import onnxruntime

        self.id, self.task = model_id, task
        root = Path(model_dir or snapshot_download(
            model_id, revision=revision, allow_patterns=["pleias_ocr/*.py", "onnx/*"],
            ignore_patterns=["*.c6bin"],
        ))
        self.ocr = _load_package(root, revision).PleiasOCR(
            root / "onnx", threads=threads, device="cpu", hw_engram_lru=hw_engram_lru,
        )
        self.inference_settings = {
            "model_revision": revision, "onnxruntime": onnxruntime.__version__,
            "device": "cpu", "threads": threads, "dtype": self.ocr.manifest["precision"],
            "pipeline": self.ocr.manifest["version"], "config": self.ocr.cfg,
            "input": "grayscale", "output": "JSON element text in reading order, including headers and footers",
        }

    def __call__(self, inputs: OCRInput) -> OCROutput:
        result = self.ocr.predict_image(np.asarray(inputs.image.convert("L")))
        elements = result["json"]["elements"]
        return OCROutput(text="\n".join(e["text"] for e in elements if e["text"]))


def _model(name: str, revision: str) -> ModelMeta:
    model_id = f"PleIAs/{name}"
    return ModelMeta(
        name=model_id, loader=PleiasOCR,
        loader_kwargs={"model_id": model_id, "revision": revision},
        supported_tasks=("line-recognition", "page-transcription"),
        family="Pleias-OCR", license="mit", reference=f"https://huggingface.co/{model_id}",
        notes="FP32 ONNX on CPU with automatic handwriting and script detection.",
    )


PLEIAS_OCR = _model("Pleias-OCR", "2010e19f4e1170e61820103093d3b907c6cfd978")
EXTENDED_REVISION = "89b7dcc8c88b5629c1a276e2a4e3523aaa532d1c"
PLEIAS_OCR_EXTENDED = _model("Pleias-OCR-Extended", EXTENDED_REVISION)
