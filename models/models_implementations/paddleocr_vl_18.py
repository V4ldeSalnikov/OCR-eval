"""PaddleOCR-VL 1.8 standalone recognizer without a layout detector."""

import torch

from models.document_generation import DocumentGenerator
from models.model_interface import OCRInput, OCROutput
from models.model_meta import ModelMeta


class PaddleOCRVL18(DocumentGenerator):
    id = "PaddlePaddle/PaddleOCR-VL-1.8"
    revision = "104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5"
    prompt = "OCR:"

    def __init__(self, task: str, device: str = "cuda"):
        super().__init__(task, device)
        self.first_page = task == "page-transcription"
        self.inference_settings.update(
            decode="text excluding special tokens", max_pixels=1280 * 28 * 28,
            use_cache={"default": True, "disabled_for_indices": [0]} if self.first_page else False,
        )

    def _recognize(self, items: list[OCRInput], use_cache: bool) -> list[OCROutput]:
        size = {
            "shortest_edge": self.processor.image_processor.size["shortest_edge"],
            "longest_edge": self.inference_settings["max_pixels"],
        }
        return self._generate(self._prepare(items, images_kwargs={"size": size}), use_cache=use_cache)

    @torch.inference_mode()
    def batch_call(self, inputs: list[OCRInput]) -> list[OCROutput]:
        # The published run reused the uncached pilot on the first page of each dataset.
        outputs = []
        if self.first_page and inputs:
            outputs = self._recognize(inputs[:1], use_cache=False)
            self.first_page = False
            inputs = inputs[1:]
        if inputs:
            outputs.extend(self._recognize(inputs, use_cache=self.task == "page-transcription"))
        return outputs


PADDLEOCR_VL_1_8 = ModelMeta(
    name=PaddleOCRVL18.id, loader=PaddleOCRVL18, family="PaddleOCR-VL",
    supported_tasks=("line-recognition", "page-transcription"), license="Apache-2.0",
    reference=f"https://huggingface.co/{PaddleOCRVL18.id}",
)
