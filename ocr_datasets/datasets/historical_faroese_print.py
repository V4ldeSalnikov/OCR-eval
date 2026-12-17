"""Historical Faroese print from Annika Simonsen's FaroeseOCR."""

from collections.abc import Iterable
from contextlib import closing
from hashlib import sha256
from io import BytesIO
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import pypdfium2 as pdfium
import requests
from datasets import load_dataset
from PIL import Image

from ocr_datasets.dataset_interface import OCRDocument, PageAnnotation, PageDatasetSource

DEFAULT_CACHE = Path(__file__).resolve().parents[2] / ".cache" / "faroese-historical-print"
SOURCE = "https://raw.githubusercontent.com/AnnikaSimonsen/FaroeseOCR"


def _file(cache, revision, path, digest):
    local = cache / digest
    if local.exists():
        data = local.read_bytes()
    else:
        response = requests.get(f"{SOURCE}/{revision}/{path}", timeout=60)
        response.raise_for_status()
        data = response.content
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected source file for {path}")
    if not local.exists():
        cache.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)
    return data


def _pages(rows, cache):
    first = rows[0]
    pdf = _file(cache, first["source_revision"], first["pdf_path"], first["pdf_sha256"])
    raw = _file(cache, first["source_revision"], first["text_path"], first["source_text_sha256"])
    lines = [" ".join(s.split()) for s in raw.decode("utf-8-sig").splitlines() if s.strip()]
    with pdfium.PdfDocument(pdf) as doc:
        for row in rows:
            text = "\n".join(lines[row["first_line"] - 1:row["last_line"]])
            # Apply offsets from the end so earlier positions stay valid.
            for edit in reversed(row["edits"]):
                text = text[:edit["start"]] + edit["insert"] + text[edit["end"]:]
            # Each page contains one full-page JPEG. Ignore the old OCR layer.
            with closing(doc[row["page"] - 1]) as page:
                image, = page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE])
                jpeg = bytes(image.get_data(decode_simple=False))
            if (
                sha256(jpeg).hexdigest() != row["image_sha256"]
                or sha256(text.encode()).hexdigest() != row["text_sha256"]
            ):
                raise ValueError(f"Image or transcription mismatch for {row['id']}")
            yield row, jpeg, text


class FaroeseHistoricalPrint(PageDatasetSource):
    id = "faroese-historical-print"
    languages = ["fo"]
    source = "V4ldeLund/Faroese-Historical-Print-OCR"
    revision = "f629bac2b01f6d74172ba81e008b998af4b1cad6"

    def __init__(self, cache_dir: Path = DEFAULT_CACHE):
        self.cache_dir = Path(cache_dir)

    def load_documents(self) -> Iterable[OCRDocument]:
        index = load_dataset(self.source, revision=self.revision, split="test")
        for publication, group in groupby(index, key=itemgetter("publication")):
            rows = list(group)
            first = rows[0]
            pages = []
            for row, jpeg, text in _pages(rows, self.cache_dir):
                with Image.open(BytesIO(jpeg)) as image:
                    pages.append(PageAnnotation(
                        name=row["id"], image=image.convert("RGB"), text=text,
                        source_bytes=jpeg,
                        metadata={"page": row["page"], "lang": "fo", "reference_type": "proofread_ocr"},
                    ))
            yield OCRDocument(
                id=Path(first["pdf_path"]).stem,
                pages=pages,
                metadata={
                    "source": self.source,
                    "revision": self.revision,
                    "split": "test",
                    "publication": publication,
                    "year": first["year"],
                    "pdf_url": f"{SOURCE}/{first['source_revision']}/{first['pdf_path']}",
                    "license": "unspecified",
                },
            )
