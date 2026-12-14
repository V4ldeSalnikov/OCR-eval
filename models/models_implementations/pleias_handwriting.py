"""Standalone Pleias Latin handwriting recognition for pre-cropped lines."""

import json
from pathlib import Path

from huggingface_hub import snapshot_download
import numpy as np

from models.model_interface import OCRInput, OCRModel, OCROutput
from models.model_meta import ModelMeta
from models.models_implementations.pleias_ocr import EXTENDED_REVISION, _load_package


REPO = "PleIAs/Pleias-OCR-Extended"
LM_PACK = "engram_v2_31lang"


class PleiasHandwriting(OCRModel):
    def __init__(self, model_id: str, task: str, use_lm: bool, threads: int = 4,
                 model_dir: str | None = None, hw_engram_lru: int = 6):
        import onnxruntime

        self.id, self.task = model_id, task
        files = ["pleias_ocr/*.py", "onnx/rec_hw_latin.onnx", "onnx/vocabs.json"]
        if use_lm:
            files += [f"onnx/{LM_PACK}/{path}" for path in ("manifest.json", "char6/*.pkl", "word3/*.pkl")]
        root = Path(model_dir or snapshot_download(REPO, revision=EXTENDED_REVISION, allow_patterns=files))
        rec = _load_package(root, EXTENDED_REVISION).rec
        bundle = root / "onnx"
        vocab = json.loads((bundle / "vocabs.json").read_bytes())["hw_latin"]
        lm = None
        if use_lm:
            pack = bundle / LM_PACK
            for language in json.loads((pack / "manifest.json").read_bytes())["languages"]:
                for table in ("char6", "word3"):
                    path = pack / table / f"{language}.pkl"
                    if not path.is_file():
                        raise FileNotFoundError(path)
            lm = rec.LazyEngramDecoder(pack, lru_max=hw_engram_lru)
        self.prepare = rec._hw_prep
        self.reader = rec.TextRecognizer(
            models={}, vocabs={}, hw_vocab=vocab, hw_engram=lm, cfg={"hw_engram_bw": 8},
            hw_model=rec.OrtSession(bundle / "rec_hw_latin.onnx", threads=threads, device="cpu"),
        )
        self.inference_settings = {
            "model_repo": REPO, "model_revision": EXTENDED_REVISION, "checkpoint": "rec_hw_latin.onnx",
            "onnxruntime": onnxruntime.__version__, "device": "cpu", "threads": threads, "dtype": "fp32",
            "input": "grayscale, Pleias _hw_prep", "routing": "direct Latin handwriting",
            "decoder": "CTC beam search with Engram" if use_lm else "greedy CTC",
            "language_model": LM_PACK if use_lm else None,
            **({"beam_width": 8, "hw_engram_lru": hw_engram_lru} if use_lm else {}),
        }

    def __call__(self, inputs: OCRInput) -> OCROutput:
        # Decode each line independently. Pleias treats a list of crops as one page.
        crop = self.prepare(np.asarray(inputs.image.convert("L")))
        reads, _ = self.reader._hw_read([crop])
        return OCROutput(text=reads[0][0].strip())


def _model(use_lm: bool) -> ModelMeta:
    name = "PleIAs/Pleias-OCR-Handwriting" + ("-LM" if use_lm else "")
    return ModelMeta(
        name=name, loader=PleiasHandwriting, supported_tasks=("line-recognition",),
        loader_kwargs={"model_id": name, "use_lm": use_lm},
        family="Pleias-OCR", license="mit", reference=f"https://huggingface.co/{REPO}",
        notes="Standalone Latin handwriting reader with " + ("Engram decoding." if use_lm else "greedy CTC."),
    )


PLEIAS_HANDWRITING = _model(use_lm=False)
PLEIAS_HANDWRITING_LM = _model(use_lm=True)
