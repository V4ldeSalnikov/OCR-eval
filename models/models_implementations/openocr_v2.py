"""Pinned OpenOCRv2 detector and CTC or autoregressive recognizer."""

import math
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import constants, snapshot_download
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from models.model_interface import OCRInput, OCRModel, OCROutput
from models.model_meta import ModelMeta


CHECKPOINT = "Yesianrohn/OpenOCRv2"
REVISION = "8737eab03a270d2707c0b8ae7ad62b21b55650c7"


def _component(folder: Path, name: str, class_name: str, device: str):
    # The checkpoint stores its Python modules at the root and weights in subfolders.
    cls = get_class_from_dynamic_module(
        f"modeling_openocrv2_{name}.{class_name}", str(folder), local_files_only=True,
    )
    model, info = cls.from_pretrained(
        folder / name, local_files_only=True, output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise RuntimeError(f"OpenOCRv2 {name} has {key}: {info[key]}")
    return model.to(device).eval()


class OpenOCRv2(OCRModel):
    def __init__(self, model_id: str, task: str, variant: str, device: str = "cuda"):
        self.id, self.task = model_id, task
        reader = f"rec_{variant.lower()}"
        components = [reader] if task == "line-recognition" else [reader, "det"]
        folder = Path(snapshot_download(
            CHECKPOINT, revision=REVISION, local_files_only=constants.HF_HUB_OFFLINE,
            allow_patterns=[pattern for name in components
                            for pattern in (f"{name}/*", f"modeling_openocrv2_{name}.py")],
        ))
        self.reader = _component(folder, reader, f"OpenOCRv2Rec{variant}Model", device)
        if len(self.reader.characters) != self.reader.config.vocab_size:
            raise RuntimeError("OpenOCRv2 character vocabulary does not match the checkpoint.")
        self.inference_settings = {
            "model": model_id, "checkpoint": CHECKPOINT, "revision": REVISION,
            "recognizer": reader, "max_text_length": self.reader.config.max_text_length,
            "device": device, "dtype": "float32", "recognition_batch_size": 32,
            "micro_batch_size": 8, "torch": str(torch.__version__),
        }
        if task == "page-transcription":
            self.detector = _component(folder, "det", "OpenOCRv2DetModel", device)
            cfg = self.detector.config
            self.inference_settings.update(
                detector="det", detector_input=cfg.image_size,
                detector_score_threshold=cfg.score_threshold, nms_threshold=cfg.nms_threshold,
                reading_order="layout", deduplicate=False, drop_score=0.0,
            )

    def __call__(self, inputs: OCRInput) -> OCROutput:
        return self.batch_call([inputs])[0]

    @torch.inference_mode()
    def batch_call(self, inputs: list[OCRInput]) -> list[OCROutput]:
        if self.task == "line-recognition":
            # The recognizer expects BGR crops. The page detector expects RGB.
            crops = [np.asarray(item.image.convert("RGB"))[..., ::-1].copy() for item in inputs]
            rows = self.reader.recognize(crops, batch_size=32, micro_batch_size=8)
            return [_output(text, [score]) for text, score in rows]

        outputs = []
        for item in inputs:
            page = self.detector.ocr(
                np.asarray(item.image.convert("RGB")), self.reader, reading_order="layout",
                batch_size=32, deduplicate=False, drop_score=0.0,
            )
            scores = [region["rec_score"] for region in page["regions"]]
            outputs.append(_output("\n".join(page["text"]), scores))
        return outputs


def _output(text: str, scores: list[float]) -> OCROutput:
    # The upstream recognizer returns NaN on a failed crop.
    if any(score is not None and math.isnan(score) for score in scores):
        raise RuntimeError("OpenOCRv2 failed to recognise a crop.")
    return OCROutput(text=text)


def _model(variant: str) -> ModelMeta:
    model_id = f"{CHECKPOINT}-{variant}"
    return ModelMeta(
        name=model_id, loader=OpenOCRv2, loader_kwargs={"model_id": model_id, "variant": variant},
        supported_tasks=("line-recognition", "page-transcription"), family="OpenOCRv2",
        license="Apache-2.0", reference=f"https://huggingface.co/{CHECKPOINT}",
    )


OPENOCR_CTC = _model("CTC")
OPENOCR_AR = _model("AR")
