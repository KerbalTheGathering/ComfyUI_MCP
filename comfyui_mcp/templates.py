"""Named, server-side workflow templates with slot substitution.

Hand-retyping a 25-node API graph on every call is slow and error-prone (a
single typo in a node wiring can produce a dependency_cycle). Instead, canonical
graphs live as JSON files under templates/ and callers fill in only the parts
that change ("slots").

Template file format (one JSON object per file in the templates/ dir):

    {
      "description": "human-readable summary",
      "slots": {
        "prompt":  {"required": true,  "description": "positive prompt"},
        "seed":    {"default": null,   "description": "int seed; null = random"},
        "width":   {"default": 1024}
      },
      "graph": { ... ComfyUI API-format graph, with {{slot}} placeholders ... }
    }

Placeholders in the graph:
  - A string that is exactly "{{seed}}" is replaced by the slot's value with its
    original type preserved (int, float, bool, null, list, dict).
  - "{{slot}}" appearing inside a larger string is substituted as text, so you
    can splice a slot into a prompt: "a photo of {{subject}}, cinematic".
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

_WHOLE_SLOT_RE = re.compile(r"^\{\{\s*(\w+)\s*\}\}$")
_INLINE_SLOT_RE = re.compile(r"\{\{\s*(\w+)\s*\}\}")


class TemplateError(Exception):
    """Raised for a missing template, unknown/missing slot, or malformed file."""


def _templates_dir() -> Path:
    return TEMPLATES_DIR


def list_templates() -> list[dict[str, Any]]:
    """List available templates with their description and slot spec."""
    directory = _templates_dir()
    if not directory.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        out.append(
            {
                "name": path.stem,
                "description": data.get("description", ""),
                "slots": data.get("slots", {}),
            }
        )
    return out


def _load_template(name: str) -> dict[str, Any]:
    # Reject path separators so `name` can't escape the templates dir.
    if "/" in name or "\\" in name or name in ("", ".", ".."):
        raise TemplateError(f"Invalid template name '{name}'.")
    path = _templates_dir() / f"{name}.json"
    if not path.is_file():
        available = ", ".join(t["name"] for t in list_templates()) or "(none)"
        raise TemplateError(f"No template named '{name}'. Available: {available}.")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        raise TemplateError(f"Template '{name}' could not be loaded: {e}") from e


def _resolve_slots(spec: dict[str, Any], provided: dict[str, Any]) -> dict[str, Any]:
    """Merge provided slot values over defaults; enforce required slots."""
    spec = spec or {}
    unknown = set(provided) - set(spec)
    if unknown:
        raise TemplateError(
            f"Unknown slot(s): {sorted(unknown)}. Valid slots: {sorted(spec)}."
        )
    resolved: dict[str, Any] = {}
    missing: list[str] = []
    for slot_name, slot_meta in spec.items():
        meta = slot_meta if isinstance(slot_meta, dict) else {}
        if slot_name in provided:
            resolved[slot_name] = provided[slot_name]
        elif "default" in meta:
            resolved[slot_name] = meta["default"]
        elif meta.get("required"):
            missing.append(slot_name)
        else:
            resolved[slot_name] = None
    if missing:
        raise TemplateError(f"Missing required slot(s): {sorted(missing)}.")
    return resolved


def _substitute(node: Any, slots: dict[str, Any]) -> Any:
    """Recursively replace {{slot}} placeholders in a graph structure."""
    if isinstance(node, dict):
        return {k: _substitute(v, slots) for k, v in node.items()}
    if isinstance(node, list):
        return [_substitute(v, slots) for v in node]
    if isinstance(node, str):
        whole = _WHOLE_SLOT_RE.match(node)
        if whole:
            # Preserve the slot value's native type (int/bool/null/etc.).
            return slots[whole.group(1)]
        # Inline: splice slot(s) into surrounding text.
        return _INLINE_SLOT_RE.sub(lambda m: str(slots.get(m.group(1), m.group(0))), node)
    return node


def render_template(name: str, slots: dict[str, Any]) -> dict[str, Any]:
    """Load template `name`, apply `slots`, and return a ready-to-submit API graph.

    Raises:
        TemplateError: unknown template, unknown/missing slot, or a placeholder
            referencing a slot not declared in the template's "slots" spec.
    """
    template = _load_template(name)
    graph = template.get("graph")
    if not isinstance(graph, dict):
        raise TemplateError(f"Template '{name}' has no 'graph' object.")
    resolved = _resolve_slots(template.get("slots", {}), slots or {})

    # Fail loudly if the graph references a slot the spec didn't declare, rather
    # than silently leaving a literal "{{typo}}" in the submitted graph.
    declared = set(resolved)
    referenced = set(_INLINE_SLOT_RE.findall(json.dumps(graph)))
    undeclared = referenced - declared
    if undeclared:
        raise TemplateError(
            f"Template '{name}' graph references undeclared slot(s): {sorted(undeclared)}."
        )
    return _substitute(graph, resolved)
