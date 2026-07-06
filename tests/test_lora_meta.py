"""Unit tests for the pure safetensors metadata reader."""

from __future__ import annotations

import json
import struct

import pytest

from comfyui_mcp.lora_meta import (
    SafetensorsError,
    read_safetensors_metadata,
    summarize_lora_metadata,
)


def _write_safetensors(path, metadata: dict | None, extra_header: dict | None = None) -> None:
    header: dict = dict(extra_header or {})
    if metadata is not None:
        header["__metadata__"] = metadata
    header_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(b"\x00\x00\x00\x00")  # pretend tensor payload -- never read


def test_reads_metadata_dict(tmp_path):
    p = tmp_path / "lora.safetensors"
    _write_safetensors(p, {"ss_sd_model_name": "sd_xl_base_1.0.safetensors", "ss_resolution": "(1024, 1024)"})
    meta = read_safetensors_metadata(p)
    assert meta["ss_sd_model_name"] == "sd_xl_base_1.0.safetensors"
    assert meta["ss_resolution"] == "(1024, 1024)"


def test_missing_metadata_key_returns_empty(tmp_path):
    p = tmp_path / "lora.safetensors"
    _write_safetensors(p, None, extra_header={"some.tensor": {"dtype": "F16"}})
    assert read_safetensors_metadata(p) == {}


def test_summarize_extracts_named_fields(tmp_path):
    p = tmp_path / "lora.safetensors"
    tag_freq = {"dataset1": {"dickbutt": 40, "meme": 5}, "dataset2": {"dickbutt": 10}}
    _write_safetensors(
        p,
        {
            "ss_sd_model_name": "base.safetensors",
            "ss_resolution": "(768, 768)",
            "ss_tag_frequency": json.dumps(tag_freq),
        },
    )
    summary = summarize_lora_metadata(read_safetensors_metadata(p))
    assert summary["base_model"] == "base.safetensors"
    assert summary["train_resolution"] == "(768, 768)"
    # dickbutt (40+10=50) ranks above meme (5)
    assert summary["trigger_words"][0] == "dickbutt"
    assert "meme" in summary["trigger_words"]


def test_modelspec_fallbacks():
    summary = summarize_lora_metadata(
        {"modelspec.architecture": "stable-diffusion-xl-v1-base", "modelspec.resolution": "1024x1024"}
    )
    assert summary["base_model"] == "stable-diffusion-xl-v1-base"
    assert summary["train_resolution"] == "1024x1024"


def test_file_not_found(tmp_path):
    with pytest.raises(SafetensorsError):
        read_safetensors_metadata(tmp_path / "nope.safetensors")


def test_too_short(tmp_path):
    p = tmp_path / "short.safetensors"
    p.write_bytes(b"\x01\x02")
    with pytest.raises(SafetensorsError):
        read_safetensors_metadata(p)


def test_implausible_header_length(tmp_path):
    p = tmp_path / "bogus.safetensors"
    p.write_bytes(struct.pack("<Q", 2**40) + b"garbage")
    with pytest.raises(SafetensorsError):
        read_safetensors_metadata(p)


def test_non_json_header(tmp_path):
    p = tmp_path / "bad.safetensors"
    body = b"not json at all!!"
    p.write_bytes(struct.pack("<Q", len(body)) + body)
    with pytest.raises(SafetensorsError):
        read_safetensors_metadata(p)
