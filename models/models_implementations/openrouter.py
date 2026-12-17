"""ScandiOCR's OpenRouter Chat Completions adapter."""

import json
import os
import time
from collections import Counter
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path

import requests
from PIL import Image, ImageChops

from models.image_encoding import image_to_png_base64
from models.model_interface import OCRInput, OCRModel, OCROutput
from models.model_meta import ModelMeta
from models.models_implementations.openai_vision import OPENAI_TASK_SETTINGS, SOL_TOKEN_LIMITS
from models.openrouter_catalog import MODELS, SOL


ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
GEMINI = "google/gemini-4-neon"
MUSE = "meta/muse-wonder"
STUDIO = ["google-ai-studio", "google-ai-studio/flex"]


def _settings(model: str, task: str) -> dict:
    system, user, limit = OPENAI_TASK_SETTINGS[task]
    if model in (GEMINI, MUSE):
        limit = 4096 if task == "line-recognition" else 8192
    elif model == SOL:
        limit = SOL_TOKEN_LIMITS[task]

    effort = "none"
    if model in (MUSE, "thinkingmachines/inkling-2-small"):
        effort = "minimal"
    elif model in (GEMINI, SOL) or model.startswith("anthropic/"):
        effort = "low"

    settings = {
        "model": model, "endpoint": ENDPOINT, "stream": False,
        "system_prompt": system, "user_prompt": user, "max_tokens": limit,
        "reasoning": {"effort": effort}, "provider_routing": "OpenRouter default",
        "image_encoding": "RGB PNG base64", "image_resize": None,
    }
    if model == SOL:
        settings.update(image_detail="original", store=False)
    elif not model.startswith("anthropic/"):
        settings["temperature"] = 0
    if model == "thinkingmachines/inkling-2-mini":
        settings["provider_routing"] = {"only": ["primeintellect", "deepinfra"]}
    elif model == GEMINI:
        # The original run changed routes during outages. Use its final route.
        settings["provider_routing"] = {"order": STUDIO, "only": STUDIO}
    return settings


class OpenRouterOCR(OCRModel):
    def __init__(self, model_id: str, task: str):
        key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not key:
            raise ValueError("Set OPENROUTER_API_KEY to evaluate OpenRouter models.")
        self.id = model_id
        self.task = task
        self.inference_settings = _settings(model_id, task)
        self._routes: Iterator[dict | str] | None = None
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {key}"

    def configure_samples(self, sample_set_id: str, hashes: list[str], count: int) -> None:
        """Replay the recorded Gemini route for each image in a verified report."""
        if self.id != GEMINI:
            return
        path = Path(__file__).parents[1] / "openrouter_gemini_routes.json"
        data = json.loads(path.read_bytes())
        schedule = data["sample_sets"].get(sample_set_id)
        if schedule is None:
            return
        # Each character represents one request in the original predictions log.
        if sha256("".join(hashes).encode()).hexdigest() != schedule["image_order_sha256"]:
            raise ValueError("Gemini routing requires the original sample order.")
        routes = data["routes"]
        codes = schedule["routes"][:count]
        self._routes = (routes[code] for code in codes)
        summary = []
        for code, n in Counter(codes).items():
            route = routes[code]
            summary.append({"order": route["order"] if isinstance(route, dict) else [route], "count": n})
        self.inference_settings["provider_routing"] = summary

    def _image_url(self, image: Image.Image) -> dict:
        encoded = image_to_png_base64(image)
        if self.id.startswith("anthropic/") and len(encoded) > 10 * 1024**2:
            # Some historical Danish pages are grayscale scans stored as RGB.
            gray = image.convert("L")
            if ImageChops.difference(image.convert("RGB"), gray.convert("RGB")).getbbox() is None:
                encoded = image_to_png_base64(gray, mode="L")
                self.inference_settings["image_encoding"] = (
                    "PNG base64, lossless grayscale when RGB base64 exceeds 10 MiB"
                )
        url = {"url": f"data:image/png;base64,{encoded}"}
        if "image_detail" in self.inference_settings:
            url["detail"] = self.inference_settings["image_detail"]
        return url

    def _request(self, payload: dict) -> dict:
        for attempt in range(5):
            response = self.session.post(
                ENDPOINT, json=payload, timeout=(15, 210), allow_redirects=False,
            )
            if response.status_code not in (408, 429, 500, 502, 503, 504, 524, 529) or attempt == 4:
                break
            delay = response.headers.get("Retry-After", "")
            time.sleep(min(int(delay), 100) if delay.isdigit() else 2**attempt)

        try:
            data = response.json()
        except ValueError:
            raise RuntimeError(f"OpenRouter returned invalid JSON (HTTP {response.status_code}).") from None
        if not isinstance(data, dict):
            raise RuntimeError("Unexpected OpenRouter response format.")
        error = data.get("error") or {}
        if response.status_code == 403 and "Output data may contain inappropriate content" in str(error):
            return {"choices": [{"finish_reason": "content_filter"}]}
        if response.status_code != 200 or error or not data.get("choices"):
            # Never include raw provider errors, headers or input images in reports.
            code = error.get("code") if isinstance(error, dict) else None
            if not isinstance(code, int):
                code = response.status_code
            raise RuntimeError(f"OpenRouter request for {self.id} failed (code {code}).")
        return data

    def __call__(self, inputs: OCRInput) -> OCROutput:
        settings = self.inference_settings
        fields = ("model", "temperature", "max_tokens", "reasoning", "stream", "store")
        payload = {key: settings[key] for key in fields if key in settings}
        # Only advance the schedule once per image, including on HTTP retries.
        route = next(self._routes) if self._routes is not None else settings["provider_routing"]
        if isinstance(route, dict):
            payload["provider"] = route
        payload["messages"] = [
            {"role": "system", "content": settings["system_prompt"]},
            {"role": "user", "content": [
                {"type": "text", "text": settings["user_prompt"]},
                {"type": "image_url", "image_url": self._image_url(inputs.image)},
            ]},
        ]
        data = self._request(payload)
        choice = data["choices"][0]
        if not isinstance(choice, dict) or "finish_reason" not in choice:
            raise RuntimeError("Missing finish reason in the OpenRouter response.")
        finish = choice["finish_reason"]
        # The leaderboard scores incomplete responses as empty predictions.
        text = (choice.get("message") or {}).get("content") if finish == "stop" else ""
        if text is None:
            text = ""
        if not isinstance(text, str):
            raise RuntimeError("Expected text in the OpenRouter response.")
        return OCROutput(text=text, inference={
            "status": "success" if finish == "stop" else "failed",
            "finish_reason": finish,
            "provider": data.get("provider"),
            "provider_route": route,
            "resolved_model": data.get("model"),
        })


def registered_models() -> Iterator[ModelMeta]:
    # Sol used OpenRouter only for Danish Fraktur. The other tasks used OpenAI directly.
    models = MODELS | {SOL: ("OpenAI/gpt-6.1-sol", "GPT-6.1", "proprietary")}
    for model_id, (_, family, license_name) in models.items():
        yield ModelMeta(
            name=model_id, loader=OpenRouterOCR, loader_kwargs={"model_id": model_id},
            supported_tasks=tuple(OPENAI_TASK_SETTINGS), family=family, license=license_name,
            languages=["da-Latn", "no-Latn", "sv-Latn"],
            reference=f"https://openrouter.ai/{model_id}",
            notes="Evaluated through OpenRouter.",
        )
