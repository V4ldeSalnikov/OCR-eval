from base64 import b64encode
from io import BytesIO

from PIL import Image


def image_to_png_bytes(image: Image.Image, *, mode: str = "RGB") -> bytes:
    buffer = BytesIO()
    image.convert(mode).save(buffer, format="PNG")
    return buffer.getvalue()


def image_to_png_base64(image: Image.Image, *, mode: str = "RGB") -> str:
    return b64encode(image_to_png_bytes(image, mode=mode)).decode("ascii")
