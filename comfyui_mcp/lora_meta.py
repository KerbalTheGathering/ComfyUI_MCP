"""Read a LoRA .safetensors file's embedded training metadata without loading it.

The safetensors format starts with an 8-byte little-endian uint64 giving the
length N of a JSON header, followed by that N-byte UTF-8 JSON header. The header
may contain a "__metadata__" key: a flat dict of string->string that training
tools (kohya-ss, etc.) stuff with `ss_*` fields, and that modelspec writes as
`modelspec.*`. We only need to read `8 + N` bytes -- no tensor data, no torch.

Surfaces the fields a LoRA-stacking workflow actually needs -- trigger words,
base model, training resolution -- which are otherwise pure guesswork.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Optional

# safetensors caps the header at 100 MB; anything past that is a malformed/hostile
# file, not a real metadata header. Guard so we never try to read a bogus length.
_MAX_HEADER_BYTES = 100 * 1024 * 1024


class SafetensorsError(Exception):
    """Raised when a file can't be parsed as safetensors metadata."""


def read_safetensors_metadata(path: Path) -> dict[str, str]:
    """Return the raw __metadata__ string dict from a safetensors file.

    Reads only the 8-byte length prefix and the JSON header -- not the weights.

    Raises:
        SafetensorsError: if the file is missing, too short, or not valid
            safetensors (bad length prefix or non-JSON header).
    """
    try:
        with open(path, "rb") as f:
            length_bytes = f.read(8)
            if len(length_bytes) < 8:
                raise SafetensorsError(f"{path} is too short to be a safetensors file.")
            (header_len,) = struct.unpack("<Q", length_bytes)
            if header_len == 0 or header_len > _MAX_HEADER_BYTES:
                raise SafetensorsError(
                    f"{path} has an implausible header length ({header_len} bytes); "
                    "it may not be a safetensors file."
                )
            header_bytes = f.read(header_len)
            if len(header_bytes) < header_len:
                raise SafetensorsError(f"{path} is truncated: header shorter than its declared length.")
    except FileNotFoundError as e:
        raise SafetensorsError(f"File not found: {path}") from e
    except OSError as e:
        raise SafetensorsError(f"Could not read {path}: {e}") from e

    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise SafetensorsError(f"{path} header is not valid JSON: {e}") from e

    metadata = header.get("__metadata__", {}) if isinstance(header, dict) else {}
    if not isinstance(metadata, dict):
        return {}
    # safetensors __metadata__ values are always strings; coerce defensively.
    return {str(k): v if isinstance(v, str) else json.dumps(v) for k, v in metadata.items()}


def _parse_trigger_words(metadata: dict[str, str]) -> list[str]:
    """Best-effort extraction of trigger words from kohya `ss_tag_frequency`.

    ss_tag_frequency is JSON of {dataset_name: {tag: count}}. The tags trained
    into the LoRA are the keys; we surface the most frequent ones, which are the
    likely activation tokens. Not every LoRA records this -- returns [] if absent.
    """
    raw = metadata.get("ss_tag_frequency")
    if not raw:
        return []
    try:
        by_dataset = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return []
    counts: dict[str, int] = {}
    if isinstance(by_dataset, dict):
        for tags in by_dataset.values():
            if isinstance(tags, dict):
                for tag, count in tags.items():
                    try:
                        counts[tag] = counts.get(tag, 0) + int(count)
                    except (TypeError, ValueError):
                        continue
    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    return [tag for tag, _ in ranked]


def summarize_lora_metadata(metadata: dict[str, str]) -> dict[str, Any]:
    """Turn a raw safetensors __metadata__ dict into the useful, named fields.

    Pulls trigger words, base model, and training resolution from the usual
    kohya `ss_*` and `modelspec.*` keys, and passes through the full raw dict so
    nothing is hidden.
    """
    base_model: Optional[str] = (
        metadata.get("ss_sd_model_name")
        or metadata.get("modelspec.architecture")
        or metadata.get("ss_base_model_version")
    )
    train_resolution: Optional[str] = (
        metadata.get("ss_resolution") or metadata.get("modelspec.resolution")
    )
    return {
        "trigger_words": _parse_trigger_words(metadata),
        "base_model": base_model,
        "train_resolution": train_resolution,
        "raw": metadata,
    }
