"""Gradio browser demo for the CIFAR-10 inference API."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any, cast

import gradio as gr
import httpx
from PIL import Image

API_URL = os.getenv("MODEL_API_URL", "http://localhost:8080").rstrip("/")
MODEL_NAME = os.getenv("MODEL_NAME", "cifar10_linear")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1")
EXPERIMENT_NAME = os.getenv("MODEL_EXPERIMENT_NAME", "cifar10-baseline")
RUN_NAME = os.getenv("MODEL_RUN_NAME", "linear-baseline-seed42")
CLASS_NAMES_PATH = Path(os.getenv("CLASS_NAMES_PATH", "/app/serving/class_names.json"))
EXAMPLES_MANIFEST = Path(os.getenv("EXAMPLES_MANIFEST", "/app/serving/demo_examples.json"))
EXAMPLES_DIRECTORY = Path(os.getenv("EXAMPLES_DIRECTORY", "/app/serving/demo_examples"))

CLASS_NAMES = [str(name) for name in json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))]
MODEL_DESCRIPTION = (
    f"**Модель:** `{EXPERIMENT_NAME}/{RUN_NAME}` · "
    f"ID `{MODEL_NAME}` · версия `{MODEL_VERSION}`  \n"
    "Классификатор CIFAR-10 обучался на изображениях размером 32×32. "
    "Для прогноза изображение отправляется в serving API; модель не загружается в браузер."
)


def _examples() -> list[list[str]]:
    if not EXAMPLES_MANIFEST.is_file():
        return []
    records = json.loads(EXAMPLES_MANIFEST.read_text(encoding="utf-8"))
    return [
        [str(EXAMPLES_DIRECTORY / str(record["file_name"]))]
        for record in records
        if (EXAMPLES_DIRECTORY / str(record["file_name"])).is_file()
    ]


def _example_labels() -> list[str]:
    if not EXAMPLES_MANIFEST.is_file():
        return []
    records = json.loads(EXAMPLES_MANIFEST.read_text(encoding="utf-8"))
    return [
        str(record["class_name"])
        for record in records
        if (EXAMPLES_DIRECTORY / str(record["file_name"])).is_file()
    ]


def predict(
    image: Image.Image | None,
) -> tuple[dict[str, float], Image.Image | None, str, str]:
    """Call the serving wrapper and format its top five class probabilities."""
    if image is None:
        return {}, None, "", "Добавьте изображение, чтобы получить предсказание."

    image_buffer = io.BytesIO()
    image.convert("RGB").save(image_buffer, format="PNG")
    try:
        response = httpx.post(
            f"{API_URL}/predict",
            files={"file": ("upload.png", image_buffer.getvalue(), "image/png")},
            timeout=10.0,
        )
    except httpx.TimeoutException:
        return (
            {},
            None,
            "",
            "**Сервис модели не ответил за 10 секунд.** Проверьте, что serving API запущен, "
            "и повторите попытку.",
        )
    except httpx.RequestError:
        return (
            {},
            None,
            "",
            "**Сервис модели недоступен.** Запустите `make demo-up` и повторите попытку.",
        )

    if response.status_code == 503:
        return (
            {},
            None,
            "",
            "**Сервис модели временно недоступен.** Убедитесь, что Triton и API работают, "
            "затем повторите попытку.",
        )
    if response.is_error:
        return (
            {},
            None,
            "",
            f"**Не удалось обработать изображение (ошибка API {response.status_code}).** "
            "Загрузите PNG или JPEG и попробуйте ещё раз.",
        )

    try:
        payload: dict[str, Any] = response.json()
        probabilities = [float(value) for value in payload["probabilities"]]
        if len(probabilities) != len(CLASS_NAMES):
            raise ValueError("Unexpected class count")
        ranked = sorted(
            zip(CLASS_NAMES, probabilities, strict=True),
            key=lambda item: item[1],
            reverse=True,
        )[:5]
    except (KeyError, TypeError, ValueError):
        return {}, None, "", "**Сервис вернул некорректный результат.** Попробуйте ещё раз."

    top_five = {name: probability for name, probability in ranked}
    model_info = (
        f"Модель: {payload.get('model_name', MODEL_NAME)} · "
        f"версия {payload.get('model_version', MODEL_VERSION)}"
    )
    preview = image.convert("RGB").resize((160, 160), Image.Resampling.NEAREST)
    return top_five, preview, model_info, ""


def build_demo() -> gr.Blocks:
    """Create the interactive upload, examples, and top-five result interface."""
    with gr.Blocks(title="Демо CIFAR-10", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# Классификация изображения\n"
            "Перетащите картинку сюда или выберите её через диалог. "
            "Предсказание появится автоматически; его также можно запустить кнопкой."
        )
        gr.Markdown(MODEL_DESCRIPTION)
        with gr.Row():
            image = gr.Image(
                label="Изображение (PNG или JPEG)",
                type="pil",
                sources=["upload", "clipboard"],
                height=360,
            )
            with gr.Column():
                results = gr.Label(label="Топ-5 классов · confidence", num_top_classes=5)
                preview = gr.Image(label="Вход модели · 32×32 (увеличенный preview)", height=180)
                model_info = gr.Textbox(label="Версия модели", interactive=False)
                status = gr.Markdown()
        submit = gr.Button("Определить класс", variant="primary")
        outputs = [results, preview, model_info, status]
        submit.click(predict, inputs=image, outputs=outputs)
        image.upload(predict, inputs=image, outputs=outputs)
        examples = _examples()
        if examples:
            gr.Examples(
                examples=examples,
                inputs=image,
                examples_per_page=5,
                label="Примеры изображений из CIFAR-10 test",
                example_labels=_example_labels(),
            )
        else:
            gr.Markdown("Примеры CIFAR-10 появятся после запуска `make demo-up`.")
    return cast(gr.Blocks, demo)


if __name__ == "__main__":
    build_demo().queue(default_concurrency_limit=8).launch(show_error=False)
