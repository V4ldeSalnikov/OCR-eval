"""Modern Faroese print from Fróðskaparrit, volumes 71 and 72."""

from collections.abc import Iterable
from itertools import groupby
from operator import itemgetter

from datasets import load_dataset

from ocr_datasets.dataset_interface import OCRDocument, PageAnnotation, PageDatasetSource


class FaroeseModernPrint(PageDatasetSource):
    id = "faroese-modern-print"
    languages = ["fo"]
    source = "V4ldeLund/Faroese-Modern-Print-OCR"
    revision = "a56df5399808884ead9ea7decd7986097b598d6a"

    def load_documents(self) -> Iterable[OCRDocument]:
        pages = load_dataset(self.source, revision=self.revision, split="test")
        for article_id, rows in groupby(pages, key=itemgetter("article_id")):
            yield OCRDocument(
                id=f"frit-{article_id}",
                metadata={
                    "source": self.source,
                    "revision": self.revision,
                    "split": "test",
                    "article_id": article_id,
                },
                pages=[
                    PageAnnotation(
                        name=row["id"],
                        image=row["image"],
                        text=row["text"],
                        metadata={
                            "page": row["pdf_page"],
                            "printed_page": row["printed_page"],
                            "doi": row["doi"],
                            "license": row["license"],
                            "lang": row["lang"],
                            "dpi": row["dpi"],
                            "reference_type": "pdf_text",
                            "reference_tool": "pdfium",
                        },
                    )
                    for row in rows
                ],
            )
