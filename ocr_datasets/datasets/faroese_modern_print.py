"""Modern Faroese print from Fróðskaparrit, volumes 71 and 72."""

from collections.abc import Iterable
from itertools import groupby

from datasets import load_dataset

from ocr_datasets.dataset_interface import OCRDocument, PageAnnotation, PageDatasetSource


class FaroeseModernPrint(PageDatasetSource):
    id = "faroese-modern-print"
    languages = ["fo"]
    source = "V4ldeLund/Faroese-Modern-Print-OCR"
    revision = "d539cd4483f9c266c537d25d13ca4e8ecbd91d3c"

    def load_documents(self) -> Iterable[OCRDocument]:
        pages = load_dataset(self.source, revision=self.revision, split="test")
        for article, rows in groupby(pages, key=lambda row: row["id"].rsplit("-p", 1)[0]):
            yield OCRDocument(
                id=article,
                metadata={"source": self.source, "revision": self.revision, "split": "test"},
                pages=[
                    PageAnnotation(
                        name=row["id"],
                        image=row["image"],
                        text=row["text"],
                        metadata={"printed_page": int(row["id"].rsplit("-p", 1)[1]), "lang": "fo"},
                    )
                    for row in rows
                ],
            )
