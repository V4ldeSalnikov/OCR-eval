"""Shared image preparation and token handling for the two document generators."""

import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.utils.versions import require_version

from models.model_interface import OCRInput, OCRModel, OCROutput


class DocumentGenerator(OCRModel):
    id: str
    revision: str
    prompt: str
    keep_tags = False

    def __init__(self, task: str, device: str = "cuda"):
        require_version("transformers>=5.25.0", "Use uv run --with transformers==5.25.0 main.py ...")
        self.task = task
        self.processor = AutoProcessor.from_pretrained(self.id, revision=self.revision)
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.id, revision=self.revision, dtype=torch.bfloat16, use_kernels=False,
        ).to(device).eval()
        self.inference_settings = {
            "model": self.id, "revision": self.revision, "device": device,
            "torch": str(torch.__version__), "transformers": transformers.__version__,
            "dtype": "bfloat16", "prompt": self.prompt, "do_sample": False,
            "max_new_tokens": {"line-recognition": 1024, "page-transcription": 4096},
        }

    def __call__(self, inputs: OCRInput) -> OCROutput:
        return self.batch_call([inputs])[0]

    def _prepare(self, inputs: list[OCRInput], **options):
        messages = [[{"role": "user", "content": [
            {"type": "image", "image": item.image.convert("RGB")},
            {"type": "text", "text": self.prompt},
        ]}] for item in inputs]
        return self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", processor_kwargs={"padding": True, "padding_side": "left", **options},
        ).to(self.model.device, dtype=torch.bfloat16)

    def _generate(self, batch, **options) -> list[OCROutput]:
        limit = self.inference_settings["max_new_tokens"][self.task]
        tokens = self.model.generate(**batch, max_new_tokens=limit, do_sample=False, **options)
        eos = self.processor.tokenizer.eos_token_id
        outputs = []
        for ids in tokens[:, batch["input_ids"].shape[1]:].tolist():
            if eos in ids:
                ids = ids[:ids.index(eos)]
            elif len(ids) >= limit:
                outputs.append(OCROutput(text="", inference={"status": "failed", "finish_reason": "length"}))
                continue
            text = self.processor.decode(
                ids, skip_special_tokens=not self.keep_tags, clean_up_tokenization_spaces=False,
            )
            outputs.append(OCROutput(text=text))
        return outputs
