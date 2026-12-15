"""Reproduce the website's size estimates; downloads configs, never weights.

Run with the evaluation environment's Python (Transformers 5.15.0).
Hugging Face access to the Gemma 3 config may require accepting its terms.
"""
from pathlib import Path
import re

import torch
import transformers

if transformers.__version__ != "5.15.0":
    raise RuntimeError("Use Transformers 5.15.0 to reproduce these recorded estimates.")

source = (Path(__file__).resolve().parents[1] / "src/data/ocr-parameters.ts").read_text()
records = re.findall(r"'([^']+)': count\((\d+), (\d+), '([a-f0-9]+)'\)", source)
for model_id, total, active, revision in re.findall(
    r"'([^']+)': \{ total: (\d+), active: (\d+), revision: '([a-f0-9]+)', source: 'config.json' \}", source
):
    repo = {'google/gemma-4-31b-it': 'google/gemma-4-31B-it',
            'google/gemma-4-26b-a4b-it': 'google/gemma-4-26B-A4B-it',
            'qwen/qwen3.5-397b-a17b': 'Qwen/Qwen3.5-397B-A17B',
            'qwen/qwen3.8-27b': 'Qwen/Qwen3.8-27B'}[model_id]
    records.append((repo, total, active, revision))
if not records:
    raise RuntimeError("No parameter records found.")
for model_id, expected_total, expected_active, revision in records:
    config = transformers.AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    with torch.device("meta"):
        # LightOn's 1B configs spell the Transformers class with uppercase OCR.
        architecture = config.architectures[0].replace("LightOnOCR", "LightOnOcr")
        model = getattr(transformers, architecture)(config)
    model.tie_weights()
    embeddings = {id(p) for module in model.modules() if isinstance(module, torch.nn.Embedding) for p in module.parameters()}
    total = sum(p.numel() for p in model.parameters())
    active = sum(p.numel() for name, p in model.named_parameters()
                 if id(p) not in embeddings and not name.startswith(("model.audio_tower.", "model.embed_audio.")))
    if model_id in ('google/gemma-4-26B-A4B-it', 'Qwen/Qwen3.5-397B-A17B'):
        text = config.text_config
        selected = text.top_k_experts if model_id.startswith('google/') else text.num_experts_per_tok
        unused = text.num_experts - selected
        active -= unused * text.num_hidden_layers * 3 * text.hidden_size * text.moe_intermediate_size
    assert (total, active) == (int(expected_total), int(expected_active)), model_id
    print(f"{model_id}: {active:,} active / {total:,} total")
    del model
