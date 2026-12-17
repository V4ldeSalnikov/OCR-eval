"""Chandra's native layout prompt, with HTML converted to text for CER/WER."""

from html.parser import HTMLParser
from pathlib import Path

from models.chat_generation import transcribe_batch
from models.model_meta import ModelMeta
from models.models_implementations.qwen3_5 import Qwen35OCR


# chandra_prompt.txt: Datalab Chandra, Apache-2.0, native OCR_LAYOUT_PROMPT.
# https://github.com/datalab-to/chandra/blob/master/chandra/prompts.py
PROMPT = Path(__file__).with_name("chandra_prompt.txt").read_text(encoding="utf-8").strip()


class _HTMLText(HTMLParser):
    BLOCKS = {"div", "p", "br", "tr", "td", "th", "li", "h1", "h2", "h3", "h4", "h5", "pre"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = []

    def handle_starttag(self, tag, attrs):
        if tag in {"br", "hr", "img", "input", "meta", "link"}:
            if not self.hidden and tag in self.BLOCKS:
                self.parts.append("\n")
            return
        if self.hidden or tag in {"script", "style"} or dict(attrs).get("data-label") in {"Image", "Figure", "Diagram"}:
            self.hidden.append(tag)
        elif tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if self.hidden:
            if tag in self.hidden:
                del self.hidden[len(self.hidden) - 1 - self.hidden[::-1].index(tag):]
        elif tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _HTMLText()
    parser.feed(html)
    parser.close()
    return "\n".join(line.strip() for line in "".join(parser.parts).splitlines() if line.strip())


class ChandraOCR(Qwen35OCR):
    def __init__(self, model_id: str, task: str, revision: str | None = None, device_map="auto"):
        super().__init__(model_id, task, revision, device_map)
        self.prompt = PROMPT
        self.max_new_tokens = 1536 if task == "line-recognition" else 6144

    @property
    def inference_settings(self) -> dict:
        return {**super().inference_settings, "postprocessing": "chandra_html_text_v1_exclude_image_descriptions"}

    def batch_call(self, inputs):
        outputs = transcribe_batch(
            inputs, model=self.model, processor=self.processor, prompt=self.prompt,
            max_new_tokens=self.max_new_tokens, template_options=self.template_options,
            image_options=self.image_options,
        )
        self.raw_outputs = [output.text for output in outputs]
        for output in outputs:
            output.text = html_to_text(output.text)
        return outputs


CHANDRA_OCR_2 = ModelMeta(
    name="datalab-to/chandra-ocr-2", loader=ChandraOCR,
    loader_kwargs={
        "model_id": "datalab-to/chandra-ocr-2",
        "revision": "af93b47dba1b47b6640c86ccf487ed2260ab9a09",
    },
    supported_tasks=("line-recognition", "page-transcription"),
    family="Chandra", license="modified-openrail-m",
    reference="https://huggingface.co/datalab-to/chandra-ocr-2",
    notes="Native layout prompt; HTML text only for CER/WER, generated image descriptions excluded. Bounded image/token budgets.",
)
