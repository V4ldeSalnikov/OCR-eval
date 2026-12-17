"""Gemma 3 OCR using the native Transformers chat processor."""

from transformers import AutoModelForImageTextToText, AutoProcessor

from models.model_interface import OCRInput, OCRModel, OCROutput
from models.chat_generation import transcribe_batch
from models.model_meta import ModelMeta


TASK_PROMPTS = {
    "line-recognition": "Transcribe the text in this image. Return only the original text in a single line, without explanation or translation.",
    "page-transcription": "Transcribe all text on this page in natural reading order. Preserve line breaks. Return only the original text, without explanation or translation.",
}


class Gemma3OCR(OCRModel):
    def __init__(self, model_id: str, task: str,
                 revision: str | None = None, device_map="auto"):
        self.id, self.task, self.profile = model_id, task, "gemma3"
        self.prompt = TASK_PROMPTS[task]
        self.max_new_tokens = 1024 if task == "line-recognition" else 4096
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.processor.tokenizer.padding_side = "left"
        self.template_options = (
            {"enable_thinking": False} if "enable_thinking" in (self.processor.chat_template or "") else {}
        )
        self.image_options = {}
        if task == "page-transcription":
            self.image_options = {
                "do_pan_and_scan": True, "pan_and_scan_min_crop_size": 256,
                "pan_and_scan_max_num_crops": 2, "pan_and_scan_min_ratio_to_activate": 1.2,
            }
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, dtype="bfloat16", device_map=device_map,
            attn_implementation="sdpa",
        ).eval()

    @property
    def inference_settings(self) -> dict:
        image_processor = self.processor.image_processor
        return {
            "model_revision": getattr(self.model.config, "_commit_hash", None),
            "dtype": str(self.model.dtype), "attention_implementation": "sdpa",
            "max_new_tokens": self.max_new_tokens, "do_sample": False,
            "chat_template_options": self.template_options, "prompt": self.prompt,
            "image_options": self.image_options,
            "image_processor": image_processor.to_dict(),
            "eos_token_id": self.model.generation_config.eos_token_id,
            "postprocessing": "none",
        }

    def __call__(self, inputs: OCRInput) -> OCROutput:
        return self.batch_call([inputs])[0]

    def batch_call(self, inputs: list[OCRInput]) -> list[OCROutput]:
        return transcribe_batch(
            inputs, model=self.model, processor=self.processor, prompt=self.prompt,
            max_new_tokens=self.max_new_tokens, template_options=self.template_options,
            image_options=self.image_options,
        )


GEMMA3_4B = ModelMeta(
    name="google/gemma-3-4b-it", loader=Gemma3OCR,
    loader_kwargs={
        "model_id": "google/gemma-3-4b-it",
        "revision": "093f9f388b31de276ce2de164bdc2081324b9767",
    },
    supported_tasks=("line-recognition", "page-transcription"),
    family="Gemma 3", license="gemma",
    reference="https://huggingface.co/google/gemma-3-4b-it",
    notes="BF16, greedy decoding, thinking disabled; zero-shot Scandinavian OCR.",
)
