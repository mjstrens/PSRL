import base64
from io import BytesIO

import gradio as gr
import numpy as np
from PIL import Image

from runtime.backend import is_lite


def _clip(value: float, minimum: float | None, maximum: float | None) -> float:
    if minimum is not None:
        value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


class ClippedNumber(gr.Number):
    is_template = True

    def preprocess(self, payload: float | None) -> float | int | None:
        if payload is None and self.value is not None:
            payload = self.value
            gr.Warning(f"{self.label}: empty value restored to {payload}.")
        if payload is None:
            return None
        return super().preprocess(_clip(payload, self.minimum, self.maximum))

    def postprocess(self, value: float | int | None) -> float | int | None:
        if value is None:
            return None
        return super().postprocess(_clip(value, self.minimum, self.maximum))


class ClippedSlider(gr.Slider):
    is_template = True

    def preprocess(self, payload: float | None) -> float:
        if payload is None:
            payload = self.value
            gr.Warning(f"{self.label}: empty value restored to {payload}.")
        return super().preprocess(_clip(payload, self.minimum, self.maximum))

    def postprocess(self, value: float | None) -> float:
        return super().postprocess(
            None if value is None else _clip(value, self.minimum, self.maximum)
        )


class PortableImage(gr.Image):
    """Use inline image data in Lite, where Gradio's file route is unavailable."""

    is_template = True

    def postprocess(self, value):
        if not is_lite() or value is None:
            return super().postprocess(value)
        if isinstance(value, str):
            if value.startswith("data:"):
                from gradio.data_classes import ImageData
                return ImageData(url=value)
            return super().postprocess(value)
        if isinstance(value, np.ndarray):
            value = Image.fromarray(value)
        if not isinstance(value, Image.Image):
            return super().postprocess(value)
        buffer = BytesIO()
        value.save(buffer, format="PNG")
        from gradio.data_classes import ImageData
        return ImageData(
            url="data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
            mime_type="image/png",
        )
