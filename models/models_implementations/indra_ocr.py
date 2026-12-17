"""Indra 1.2 in OCR mode, including equations and page headers and footers."""

import cv2
import numpy as np
from huggingface_hub import constants, snapshot_download

from models.image_encoding import image_to_png_bytes
from models.model_interface import OCRInput, OCRModel, OCROutput
from models.model_meta import ModelMeta


MODEL_ID = "datalab-to/indra-ocr"
REVISION = "a04fa100e778192aa54d040a983983c6d3ee4ce5"


class IndraOCR(OCRModel):
    def __init__(self, task: str):
        try:
            import indra_ocr
        except ImportError as exc:
            raise ImportError("Run Indra with uv run --with indra-ocr==1.2.0 main.py ...") from exc

        self.id, self.task = MODEL_ID, task
        path = snapshot_download(
            MODEL_ID, revision=REVISION, allow_patterns=["*.onnx", "*.npz", "*.json", "LICENSE"],
            ignore_patterns=["math_dec_step.onnx"], local_files_only=constants.HF_HUB_OFFLINE,
        )
        options = dict(threads=2, mode="ocr", math=True, furniture=True)
        self.engine = indra_ocr.load(path=path, **options)
        self.inference_settings = {
            "model": MODEL_ID, "revision": REVISION, "version": indra_ocr.__version__,
            "device": "cpu", "output": "Page.text", **options,
        }

    def __call__(self, inputs: OCRInput) -> OCROutput:
        data = inputs.source_bytes or image_to_png_bytes(inputs.image)
        gray = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        page = self.engine.ocr(gray)
        return OCROutput(text=page.text() if callable(page.text) else page.text)


INDRA = ModelMeta(
    name=MODEL_ID, loader=IndraOCR, supported_tasks=("line-recognition", "page-transcription"),
    family="Indra", license="Datalab OpenRAIL-M", reference=f"https://huggingface.co/{MODEL_ID}",
)
