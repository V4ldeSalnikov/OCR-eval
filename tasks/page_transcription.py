from collections.abc import Iterable

from pydantic_evals import Case

from metrics.metrics import cer, wer
from models.model_interface import OCRInput
from ocr_datasets.dataset_interface import OCRDatasetSource, PageDatasetSource
from tasks.task_interface import OCRTask


class PageTranscriptionTask(OCRTask):
    id = "page-transcription"
    metrics = {"cer": cer, "wer": wer}

    def _build_cases(self, source: OCRDatasetSource) -> Iterable[Case]:
        if not isinstance(source, PageDatasetSource):
            raise TypeError(
                f"Task '{self.id}' requires a page dataset source: {source.id}"
            )

        for document in source.load_documents():
            for page in document.pages:
                yield Case(
                    name=page.name,
                    inputs=OCRInput(image=page.image, source_bytes=page.source_bytes),
                    expected_output=page.text,
                    metadata={**document.metadata, **page.metadata},
                )
