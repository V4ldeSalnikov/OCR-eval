from abc import ABC, abstractmethod
from PIL import Image
from dataclasses import dataclass, field

@dataclass
class OCRInput:
    """
    Data class for input of OCR
    """
    image : Image.Image
    source_bytes: bytes | None = field(default=None, repr=False)

@dataclass
class OCROutput:
    """
    Data class for output of OCR
    """
    text : str
    inference: dict | None = None

class OCRModel(ABC):

    """
    Abstract class to standardize the datasets

    Attributes :
    id - name of the model
    task - evaluation task configured for this model instance
    """
    id : str
    task : str

    @abstractmethod
    def __call__(self, inputs : OCRInput) -> OCROutput:
        ...
    def batch_call(self, inputs: list[OCRInput]) -> list[OCROutput]:
        return [self(inpt) for inpt in inputs]

