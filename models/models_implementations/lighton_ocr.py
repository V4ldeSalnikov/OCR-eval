"""LightOnOCR transcription with the checkpoint's native image-only prompt."""

from PIL import Image
from transformers import (
    AutoProcessor,
    LightOnOcrForConditionalGeneration,
    LightOnOcrProcessor,
    Qwen3_5ForConditionalGeneration,
)

from models.model_interface import OCRInput, OCRModel, OCROutput
from models.model_meta import ModelMeta


class LightOnOCR(OCRModel):
    def __init__(self, model_id: str, task: str, qwen: bool = False,
                 revision: str | None = None, device_map="auto"):
        self.id, self.task = model_id, task
        self.max_new_tokens = 1024 if task == "line-recognition" else 4096
        self.max_image_edge = 2048 if qwen else 1540
        self.template_options = {"enable_thinking": False} if qwen else {}
        self.checkpoint_key_mapping = (
            {r"^language_model\.model\.": "model.language_model."}
            if "LightOnOCR-3-1B" in model_id else {}
        )
        processor_class = AutoProcessor if qwen else LightOnOcrProcessor
        model_class = Qwen3_5ForConditionalGeneration if qwen else LightOnOcrForConditionalGeneration
        self.processor = processor_class.from_pretrained(model_id, revision=revision)
        self.processor.tokenizer.padding_side = "left"
        self.model, loading_info = model_class.from_pretrained(
            model_id, revision=revision, dtype="bfloat16", device_map=device_map,
            attn_implementation="sdpa", output_loading_info=True,
            key_mapping=self.checkpoint_key_mapping or None,
        )
        problems = {key: loading_info[key] for key in
                    ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
                    if loading_info.get(key)}
        if problems:
            raise RuntimeError(f"Checkpoint did not load completely: {problems}")
        self.model.eval()

    @property
    def inference_settings(self) -> dict:
        return {
            "model_revision": getattr(self.model.config, "_commit_hash", None),
            "dtype": str(self.model.dtype), "attention_implementation": "sdpa",
            "max_new_tokens": self.max_new_tokens, "do_sample": False,
            "use_cache": True, "prompt": "",
            "chat_template_options": self.template_options,
            "max_image_edge": self.max_image_edge,
            "image_resize": "PIL LANCZOS, preserve aspect ratio, downscale only",
            "image_processor": self.processor.image_processor.to_dict(),
            "eos_token_id": self.model.generation_config.eos_token_id,
            "postprocessing": "none",
            **({"checkpoint_key_mapping": self.checkpoint_key_mapping}
               if self.checkpoint_key_mapping else {}),
        }

    def __call__(self, inputs: OCRInput) -> OCROutput:
        return self.batch_call([inputs])[0]

    def batch_call(self, inputs: list[OCRInput]) -> list[OCROutput]:
        conversations = []
        for item in inputs:
            image = item.image.convert("RGB")
            image.thumbnail((self.max_image_edge, self.max_image_edge), Image.Resampling.LANCZOS)
            conversations.append([{"role": "user", "content": [{"type": "image", "image": image}]}])
        model_inputs = self.processor.apply_chat_template(
            conversations, add_generation_prompt=True, **self.template_options,
            tokenize=True, return_dict=True, return_tensors="pt",
            processor_kwargs={"padding": True},
        ).to(self.model.device, dtype=self.model.dtype)
        # Some checkpoints retain use_cache=False from training; enable it for decoding.
        generated = self.model.generate(
            **model_inputs, do_sample=False, use_cache=True,
            max_new_tokens=self.max_new_tokens,
        )
        texts = self.processor.batch_decode(
            generated[:, model_inputs["input_ids"].shape[1]:],
            skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )
        return [OCROutput(text=text) for text in texts]


def _model(name: str, qwen: bool = False) -> ModelMeta:
    model_id = f"lightonai/{name}"
    return ModelMeta(
        name=model_id, loader=LightOnOCR,
        loader_kwargs={"model_id": model_id, "qwen": qwen},
        supported_tasks=("line-recognition", "page-transcription"),
        family="LightOnOCR", license="apache-2.0",
        reference=f"https://huggingface.co/{model_id}",
        notes="BF16, greedy decoding, image-only transcription; generation cache enabled.",
    )


LIGHTON3_08B = _model("LightOnOCR-3-0.8B", qwen=True)
LIGHTON2_1B = _model("LightOnOCR-2-1B")
LIGHTON3_1B = _model("LightOnOCR-3-1B")
LIGHTON3_4B = _model("LightOnOCR-3-4B", qwen=True)
