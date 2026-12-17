from models.model_meta import ModelMeta
from models.models_implementations import (
    anthropic_vision,
    chandra_ocr,
    easyocr_adapter,
    gemma3,
    gemma4,
    glm_ocr,
    got_ocr2,
    granite_docling,
    indra_ocr,
    lighton_ocr,
    mistral_ocr,
    nemotron_ocr,
    ocria,
    openai_vision,
    openocr_v2,
    openrouter,
    paddleocr_vl,
    paddleocr_vl_18,
    pleias_handwriting,
    pleias_ocr,
    qwen2_vl,
    qwen3_vl,
    qwen3_5,
    smolvlm,
    tesseract_adapter,
    transkribus,
    trocr,
)
from typing import Any

model_modules = [
    anthropic_vision,
    chandra_ocr,
    easyocr_adapter,
    gemma3,
    gemma4,
    glm_ocr,
    got_ocr2,
    granite_docling,
    indra_ocr,
    lighton_ocr,
    mistral_ocr,
    nemotron_ocr,
    ocria,
    openai_vision,
    openocr_v2,
    paddleocr_vl,
    paddleocr_vl_18,
    pleias_handwriting,
    pleias_ocr,
    qwen3_vl,
    qwen2_vl,
    qwen3_5,
    smolvlm,
    tesseract_adapter,
    transkribus,
    trocr,
]

MODEL_REGISTRY = {model.name: model for model in openrouter.registered_models()}

for module in model_modules:
    for mdl in vars(module).values():
        if isinstance(mdl, ModelMeta):
            MODEL_REGISTRY[mdl.name] = mdl

def get_model_meta(name: str) -> ModelMeta:
    try:
        return MODEL_REGISTRY[name]
    except KeyError :
        raise KeyError(f"Unknown model '{name}'.")

def get_model(name: str, task: str, **overrides: Any):
    return get_model_meta(name).load(task, **overrides)
