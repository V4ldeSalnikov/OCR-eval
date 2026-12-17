"""NVIDIA Nemotron OCR v2 multilingual detector and paragraph recognizer."""

from io import BytesIO
from pathlib import Path
import sys

from huggingface_hub import constants, snapshot_download
import torch

from models.image_encoding import image_to_png_bytes
from models.model_interface import OCRInput, OCRModel, OCROutput
from models.model_meta import ModelMeta


MODEL_ID = "nvidia/nemotron-ocr-v2"
REVISION = "0e83e83f17943524b90afa6c0fd82ac2bc1a40ca"


class NemotronOCR(OCRModel):
    def __init__(self, task: str):
        if not torch.cuda.is_available():
            raise RuntimeError("Nemotron OCR v2 requires an NVIDIA GPU and the CUDA toolkit.")
        from models.nemotron_extension import load_extension

        self.id, self.task = MODEL_ID, task
        root = Path(snapshot_download(
            MODEL_ID, revision=REVISION, local_files_only=constants.HF_HUB_OFFLINE,
            allow_patterns=["nemotron-ocr/src/*", "nemotron-ocr/cpp/*", "v2_multilingual/*"],
        ))
        package = root / "nemotron-ocr"
        load_extension(package, REVISION)
        sys.path.insert(0, str(package / "src"))
        try:
            from nemotron_ocr.inference.pipeline_v2 import NemotronOCRV2
        finally:
            sys.path.pop(0)
        self.engine = NemotronOCRV2(model_dir=str(root / "v2_multilingual"))
        self.inference_settings = {
            "model": MODEL_ID, "revision": REVISION, "checkpoint": "v2_multilingual",
            "device": "cuda", "torch": str(torch.__version__), "merge_level": "paragraph",
        }

    def __call__(self, inputs: OCRInput) -> OCROutput:
        return self.batch_call([inputs])[0]

    @torch.inference_mode()
    def batch_call(self, inputs: list[OCRInput]) -> list[OCROutput]:
        images = [BytesIO(item.source_bytes or image_to_png_bytes(item.image)) for item in inputs]
        pages = self.engine(images, merge_level="paragraph")
        return [OCROutput(text="\n".join(row["text"] for row in page if row.get("text"))) for page in pages]


NEMOTRON_OCR_V2 = ModelMeta(
    name=MODEL_ID, loader=NemotronOCR, family="Nemotron OCR",
    supported_tasks=("line-recognition", "page-transcription"),
    license="NVIDIA Open Model License", reference=f"https://huggingface.co/{MODEL_ID}",
)
