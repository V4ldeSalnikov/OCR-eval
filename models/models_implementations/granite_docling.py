"""Granite Docling V2 with the OCR-only DocLang prompt."""

import html
import re

import torch

from models.document_generation import DocumentGenerator
from models.model_interface import OCRInput, OCROutput
from models.model_meta import ModelMeta


def doclang_to_text(text: str) -> str:
    # Protect literal angle brackets in CDATA before stripping document tags.
    text = re.sub(r"<!\[CDATA\[(.*?)\]\]>", lambda m: html.escape(m[1], quote=False), text, flags=re.S)
    blocks = (
        "text|heading|page_header|page_footer|paragraph|section_header|list|list_item|"
        "title|caption|footnote|formula|fcel|nl|ched|rhed|row_header|code|line_break|br"
    )
    text = re.sub(rf"</?(?:{blocks})(?:\s[^<>]*)?/?>", "\n", text)
    return html.unescape(re.sub(r"</?[a-zA-Z_][\w.-]*(?:\s[^<>]*)?/?>|<loc_\d+>|<\|[^<>]+\|>", "", text)).strip()


class GraniteDocling(DocumentGenerator):
    id = "ibm-granite/granite-docling-v2-500m"
    revision = "5c755096c2bda47ca448794fb842f758dd959a58"
    prompt = "<doclang> [<ocr>]"
    keep_tags = True

    def __init__(self, task: str, device: str = "cuda"):
        super().__init__(task, device)
        self.inference_settings.update(
            fine_route="density router",
            decode="DocLang text with block separators, CDATA and XML entities decoded",
        )

    @torch.inference_mode()
    def batch_call(self, inputs: list[OCRInput]) -> list[OCROutput]:
        batch = self._prepare(inputs, fine_route=False)
        routes = self.model.model.predict_fine_route(
            batch["pixel_values"], batch["pixel_attention_mask"],
        ).flatten().tolist()
        # Process each resolution separately, restoring the original image order.
        outputs = {}
        for fine in (False, True):
            indices = [i for i, flag in enumerate(routes) if bool(flag) == fine]
            if not indices:
                continue
            group = batch if not fine and len(indices) == len(inputs) else self._prepare(
                [inputs[i] for i in indices], fine_route=fine,
            )
            for i, output in zip(indices, self._generate(group), strict=True):
                output.text = doclang_to_text(output.text)
                outputs[i] = output
        return [outputs[i] for i in range(len(inputs))]


GRANITE_DOCLING = ModelMeta(
    name=GraniteDocling.id, loader=GraniteDocling, family="Granite Docling",
    supported_tasks=("line-recognition", "page-transcription"), license="Apache-2.0",
    reference=f"https://huggingface.co/{GraniteDocling.id}",
)
