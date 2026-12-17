from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from hashlib import sha256
from itertools import islice

from pydantic_evals import Case, Dataset

from models.image_encoding import image_to_png_bytes
from ocr_datasets.dataset_interface import OCRDatasetSource


MetricInput = str | list[str]
OCRMetric = Callable[[MetricInput, MetricInput], float]


class OCRTask(ABC):
    id: str
    metrics: dict[str, OCRMetric]

    def calculate_metrics(
        self,
        model_output: MetricInput,
        ground_truth: MetricInput,
    ) -> dict[str, float]:
        return {
            name: metric(model_output, ground_truth)
            for name, metric in self.metrics.items()
        }

    @abstractmethod
    def _build_cases(self, source: OCRDatasetSource) -> Iterable[Case]:
        ...

    def build_dataset(
        self,
        source: OCRDatasetSource,
        max_examples: int | None = None,
        *,
        sample_cases: list[dict] | None = None,
    ) -> Dataset:
        cases = self._build_cases(source)
        if sample_cases is None:
            selected = list(islice(cases, max_examples))
        else:
            selected = _match_samples(cases, sample_cases[:max_examples])
        return Dataset(name=source.id, cases=selected)


def _match_samples(cases: Iterable[Case], samples: list[dict]) -> list[Case]:
    """Verify the published inputs before inference, without loading the entire split into memory."""
    wanted = {row["name"]: row for row in samples}
    if not wanted or len(wanted) != len(samples):
        raise ValueError("The sample report must contain cases with unique names.")
    matched = {}
    for case in cases:
        row = wanted.pop(case.name, None)
        if row is None:
            continue
        # The Danish Fraktur loader already verifies the original JPEG checksum.
        digest = (case.metadata or {}).get("image_sha256")
        if not digest:
            digest = sha256(image_to_png_bytes(case.inputs.image)).hexdigest()
        if digest != row["image_sha256"] or case.expected_output != row["reference"]:
            raise ValueError(f"Image or reference differs from the report for {case.name}.")
        matched[case.name] = case
        if not wanted:
            break
    if wanted:
        raise ValueError(f"Missing {len(wanted)} samples, including {next(iter(wanted))}.")
    return [matched[row["name"]] for row in samples]
