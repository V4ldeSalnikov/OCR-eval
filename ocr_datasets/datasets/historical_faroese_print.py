"""Historical Faroese print from Annika Simonsen's FaroeseOCR."""

from collections.abc import Iterable
from io import BytesIO
from itertools import groupby

from datasets import Image as DatasetImage, load_dataset
from PIL import Image

from ocr_datasets.dataset_interface import OCRDocument, PageAnnotation, PageDatasetSource


class FaroeseHistoricalPrint(PageDatasetSource):
    id = "faroese-historical-print"
    languages = ["fo"]
    source = "V4ldeLund/Faroese-Historical-Print-OCR"
    revision = "15ee7a315f05548fac78481967717772322151c8"

    def load_documents(self) -> Iterable[OCRDocument]:
        dataset = load_dataset(self.source, revision=self.revision, split="test")
        # Keep the original JPEG for engines that decode the scan directly.
        dataset = dataset.cast_column("image", DatasetImage(decode=False))
        for issue, rows in groupby(dataset, key=lambda row: row["id"].rsplit("-p", 1)[0]):
            pages = []
            for row in rows:
                jpeg = row["image"]["bytes"]
                with Image.open(BytesIO(jpeg)) as image:
                    pages.append(PageAnnotation(
                        name=row["id"],
                        image=image.convert("RGB"),
                        source_bytes=jpeg,
                        text=row["text"],
                        metadata={"page": int(row["id"].rsplit("-p", 1)[1]), "lang": "fo"},
                    ))
            yield OCRDocument(
                id=issue,
                pages=pages,
                metadata={"source": self.source, "revision": self.revision, "split": "test"},
            )
