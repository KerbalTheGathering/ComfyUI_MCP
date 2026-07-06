"""Tests for server-level helpers: JSON-string coercion and image downscaling."""

from __future__ import annotations

import io

import pytest
from PIL import Image as PILImage

from comfyui_mcp.server import QueuePromptInput, RunTemplateInput, _downscale_image


def test_queue_prompt_accepts_dict():
    m = QueuePromptInput(prompt={"3": {"class_type": "KSampler", "inputs": {}}})
    assert m.prompt["3"]["class_type"] == "KSampler"


def test_queue_prompt_accepts_json_string():
    m = QueuePromptInput(prompt='{"3": {"class_type": "KSampler", "inputs": {}}}')
    assert m.prompt["3"]["class_type"] == "KSampler"


def test_queue_prompt_rejects_bad_json_string():
    with pytest.raises(ValueError):
        QueuePromptInput(prompt="{not valid json")


def test_run_template_slots_json_string():
    m = RunTemplateInput(name="txt2img", slots='{"checkpoint": "m", "positive_prompt": "x"}')
    assert m.slots["checkpoint"] == "m"


def _png_bytes(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    PILImage.new("RGB", (w, h), (120, 30, 200)).save(buf, format="PNG")
    return buf.getvalue()


def test_downscale_shrinks_large_image():
    data, fmt = _downscale_image(_png_bytes(2000, 1000), max_dim=512, fmt="png")
    with PILImage.open(io.BytesIO(data)) as img:
        assert max(img.size) == 512
    assert fmt == "png"


def test_downscale_leaves_small_image_untouched():
    original = _png_bytes(300, 200)
    data, fmt = _downscale_image(original, max_dim=512, fmt="png")
    assert data == original  # unchanged bytes
