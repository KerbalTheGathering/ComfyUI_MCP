"""Filesystem configuration and path-safety helpers.

Several newer tools need the MCP process (which runs on the Windows host, next
to ComfyUI) to touch the local filesystem -- something the HTTP-only tools never
did:

  - comfyui_save_output writes finished renders into a folder the assistant's
    sandbox can see (the "mount").
  - comfyui_get_lora_metadata reads a few KB of a LoRA .safetensors header off
    disk to surface its trigger words / base model.

Both are gated behind explicit, configurable roots and a traversal check so a
tool call can never be steered into reading or writing arbitrary host paths.

Config (all optional; set via real env vars or the .env file):
    COMFYUI_MOUNT_DIR   where comfyui_save_output writes. Default is the folder
                        mounted into the assistant's sandbox.
    COMFYUI_LORA_DIR    directory holding LoRA .safetensors, for metadata reads.
                        (ComfyUI's API lists LoRA *names* but not their path.)
    COMFYUI_MODELS_DIR  parent 'models' dir; COMFYUI_LORA_DIR falls back to
                        <COMFYUI_MODELS_DIR>/loras when the former is unset.
    COMFYUI_OUTPUT_DIR  ComfyUI's output/ dir (optional; unused fast-path today).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

# Documented in comfyui_mcp_improvements.md: the assistant's mounted folder maps
# to E:\Claude\Projects\Krea2 on Windows, so default saves land somewhere the
# sandbox can immediately see them.
DEFAULT_MOUNT_DIR = r"E:\Claude\Projects\Krea2\comfy_out"


class ConfigError(Exception):
    """Raised when a filesystem tool is used but its required path isn't configured.

    Message is meant to be shown to the agent so it can tell the user what env
    var to set.
    """


def _env_path(name: str) -> Optional[Path]:
    value = os.environ.get(name, "").strip()
    return Path(value) if value else None


def mount_dir() -> Path:
    """Root directory comfyui_save_output writes into (COMFYUI_MOUNT_DIR)."""
    return _env_path("COMFYUI_MOUNT_DIR") or Path(DEFAULT_MOUNT_DIR)


def lora_dir() -> Optional[Path]:
    """Directory holding LoRA .safetensors files, or None if not configured.

    Prefers COMFYUI_LORA_DIR; falls back to <COMFYUI_MODELS_DIR>/loras.
    """
    explicit = _env_path("COMFYUI_LORA_DIR")
    if explicit is not None:
        return explicit
    models = _env_path("COMFYUI_MODELS_DIR")
    if models is not None:
        return models / "loras"
    return None


def output_dir() -> Optional[Path]:
    """ComfyUI's output/ dir, if configured (COMFYUI_OUTPUT_DIR). Optional."""
    return _env_path("COMFYUI_OUTPUT_DIR")


def resolve_within(root: Path, *parts: str) -> Path:
    """Join user-supplied path parts onto `root` and confirm the result stays inside it.

    Guards every filesystem tool: even if a caller passes '..' segments or an
    absolute path, the resolved target must remain under `root` or we raise.

    Raises:
        ConfigError: if the resolved path would escape `root`.
    """
    root_resolved = root.expanduser().resolve()
    # Treat each part as relative; an absolute part would otherwise reset the join.
    candidate = root_resolved
    for part in parts:
        if part:
            candidate = candidate / str(part).lstrip("/\\")
    candidate = candidate.resolve()

    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise ConfigError(
            f"Refusing to access {candidate}: it is outside the allowed directory "
            f"{root_resolved}. Check the filename/subfolder for '..' or absolute paths."
        )
    return candidate
