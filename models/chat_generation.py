"""Greedy decoding for single-image OCR chat prompts."""

from models.model_interface import OCRInput, OCROutput


def transcribe_batch(
    inputs: list[OCRInput], *, model, processor, prompt: str,
    max_new_tokens: int, template_options: dict, image_options: dict,
) -> list[OCROutput]:
    conversations = [[{"role": "user", "content": [
        {"type": "image", "image": item.image.convert("RGB")},
        {"type": "text", "text": prompt},
    ]}] for item in inputs]
    batch = processor.apply_chat_template(
        conversations, add_generation_prompt=True, **template_options,
        tokenize=True, return_dict=True, return_tensors="pt",
        processor_kwargs={"padding": True, "images_kwargs": image_options},
    ).to(model.device, dtype=model.dtype)
    sequences = model.generate(**batch, do_sample=False, max_new_tokens=max_new_tokens)
    tokens = sequences[:, batch["input_ids"].shape[1]:]
    texts = processor.batch_decode(
        tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False,
    )
    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos or [])
    # The published runs score generations that never reached EOS as empty.
    return [
        OCROutput(text=text) if stop_ids.intersection(ids) else
        OCROutput(text="", inference={"status": "failed", "finish_reason": "length"})
        for ids, text in zip(tokens.tolist(), texts, strict=True)
    ]
