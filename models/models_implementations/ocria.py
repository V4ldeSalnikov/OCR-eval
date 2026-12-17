"""OCRia Nano via the matching LiteParse release for each checkpoint."""

import os
from pathlib import Path

from models.image_encoding import image_to_png_bytes
from models.model_interface import OCRInput, OCRModel, OCROutput
from models.model_meta import ModelMeta


class OCRiaNano(OCRModel):
    def __init__(self, model_id: str, task: str, version: str, liteparse_version: str, revision: str):
        try:
            import liteparse
            from liteparse import LiteParse, models
        except ImportError as exc:
            raise ImportError(f"Run {model_id} with uv run --with liteparse=={liteparse_version} main.py ...") from exc

        self.id, self.task = model_id, task
        if liteparse.__version__ != liteparse_version:
            raise RuntimeError(f"{model_id} requires --with liteparse=={liteparse_version}")

        # LiteParse installs all versions under the same package name. Keep them separate.
        cache = Path.home() / ".cache" / "scandiocr" / "ocria" / version
        os.environ.setdefault("LITEPARSE_MODEL_DIR", str(cache))
        info = next((m for m in models.list() if m.name == "ocria-nano"), None)
        if info is not None and info.version != version:
            raise RuntimeError(f"Set LITEPARSE_MODEL_DIR to a directory for OCRia Nano {version}.")
        if info is None or not info.complete:
            models.pull(f"ocria-nano@{version}")
            if not any(m.complete and m.name == "ocria-nano" and m.version == version for m in models.list()):
                raise RuntimeError(f"LiteParse could not install OCRia Nano {version}.")
        options = dict(
            ocr_backend="ocria-nano", output_format="text", keep_headers_footers=True,
            num_workers=1, quiet=True, continue_on_page_error=False,
        )
        self.engine = LiteParse(**options)
        self.inference_settings = {
            "model": model_id, "revision": revision, "version": version,
            "liteparse": liteparse_version, "device": "cpu", **options,
        }

    def __call__(self, inputs: OCRInput) -> OCROutput:
        data = inputs.source_bytes or image_to_png_bytes(inputs.image)
        return OCROutput(text=self.engine.parse(data).text)


def _model(version: str, liteparse_version: str, revision: str) -> ModelMeta:
    model_id = f"llamaindex/OCRia-nano-{version.rsplit('.', 1)[0]}"
    return ModelMeta(
        name=model_id, loader=OCRiaNano, supported_tasks=("line-recognition", "page-transcription"),
        loader_kwargs=dict(model_id=model_id, version=version, liteparse_version=liteparse_version, revision=revision),
        family="OCRia Nano", license="OCRia Nano Model License",
        reference="https://huggingface.co/llamaindex/OCRia-nano",
    )


OCRIA_10 = _model("1.0.1", "2.22.0", "fcc83535ef41d3d67684cec5878c29a3d880e976")
OCRIA_15 = _model("1.5.1", "2.24.0", "acdb19905831e1ab757e9c52d2c41acdf93ad9e7")
