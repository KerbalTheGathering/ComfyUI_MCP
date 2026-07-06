"""Unit tests for the template loader and slot substitution."""

from __future__ import annotations

import json

import pytest

from comfyui_mcp import templates
from comfyui_mcp.templates import (
    TemplateError,
    list_templates,
    render_template,
    _substitute,
)


def test_whole_slot_preserves_type():
    graph = {"n": {"inputs": {"seed": "{{seed}}", "steps": "{{steps}}"}}}
    out = _substitute(graph, {"seed": 12345, "steps": 20})
    assert out["n"]["inputs"]["seed"] == 12345  # int, not "12345"
    assert isinstance(out["n"]["inputs"]["seed"], int)
    assert out["n"]["inputs"]["steps"] == 20


def test_inline_slot_splices_text():
    graph = {"text": "a photo of {{subject}}, cinematic"}
    out = _substitute(graph, {"subject": "a lighthouse"})
    assert out["text"] == "a photo of a lighthouse, cinematic"


def test_shipped_txt2img_renders():
    graph = render_template(
        "txt2img",
        {"checkpoint": "model.safetensors", "positive_prompt": "a cat", "seed": 7},
    )
    assert graph["4"]["inputs"]["ckpt_name"] == "model.safetensors"
    assert graph["6"]["inputs"]["text"] == "a cat"
    assert graph["3"]["inputs"]["seed"] == 7
    assert isinstance(graph["3"]["inputs"]["seed"], int)
    # unfilled optional slot falls back to its default
    assert graph["7"]["inputs"]["text"] == ""


def test_missing_required_slot():
    with pytest.raises(TemplateError, match="required"):
        render_template("txt2img", {"checkpoint": "m.safetensors"})  # no positive_prompt


def test_unknown_slot_rejected():
    with pytest.raises(TemplateError, match="Unknown slot"):
        render_template(
            "txt2img",
            {"checkpoint": "m", "positive_prompt": "x", "bogus": 1},
        )


def test_unknown_template():
    with pytest.raises(TemplateError, match="No template named"):
        render_template("does_not_exist", {})


def test_path_traversal_name_rejected():
    with pytest.raises(TemplateError, match="Invalid template name"):
        render_template("../secrets", {})


def test_list_templates_includes_txt2img():
    names = [t["name"] for t in list_templates()]
    assert "txt2img" in names


def test_undeclared_placeholder_detected(tmp_path, monkeypatch):
    # A template whose graph references a slot not in its "slots" spec should fail
    # loudly rather than submit a literal "{{typo}}".
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({
        "slots": {"a": {"default": 1}},
        "graph": {"n": {"inputs": {"x": "{{a}}", "y": "{{typo}}"}}},
    }))
    monkeypatch.setattr(templates, "TEMPLATES_DIR", tmp_path)
    with pytest.raises(TemplateError, match="undeclared slot"):
        render_template("bad", {})
