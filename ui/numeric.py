import gradio as gr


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
