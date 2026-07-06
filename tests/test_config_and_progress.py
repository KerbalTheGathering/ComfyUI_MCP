"""Unit tests for path-safety, the ws-url helper, and the progress tracker's
message handling (all pure / no live server)."""

from __future__ import annotations

import pytest

from comfyui_mcp.config import ConfigError, resolve_within
from comfyui_mcp.progress import ProgressTracker, http_to_ws_url


# ---- path safety ------------------------------------------------------------

def test_resolve_within_ok(tmp_path):
    target = resolve_within(tmp_path, "sub", "file.png")
    assert str(target).startswith(str(tmp_path.resolve()))
    assert target.name == "file.png"


def test_resolve_within_blocks_traversal(tmp_path):
    with pytest.raises(ConfigError):
        resolve_within(tmp_path, "../../etc/passwd")


def test_resolve_within_strips_absolute(tmp_path):
    # An absolute-looking part must not escape the root; leading slashes stripped.
    target = resolve_within(tmp_path, "/abs/name.png")
    assert str(target).startswith(str(tmp_path.resolve()))


# ---- ws url derivation ------------------------------------------------------

def test_http_to_ws_url():
    assert http_to_ws_url("http://127.0.0.1:8188", "abc") == "ws://127.0.0.1:8188/ws?clientId=abc"


def test_https_to_wss_url():
    assert http_to_ws_url("https://example.com", "xyz") == "wss://example.com/ws?clientId=xyz"


# ---- progress message handling ---------------------------------------------

def test_progress_flow():
    t = ProgressTracker("http://127.0.0.1:8188", "cid")
    t._handle({"type": "execution_start", "data": {"prompt_id": "p1"}})
    t._handle({"type": "executing", "data": {"node": "3", "prompt_id": "p1"}})
    t._handle({"type": "progress", "data": {"value": 5, "max": 20, "prompt_id": "p1"}})
    state = t.get("p1")
    assert state["status"] == "running"
    assert state["step"] == 5 and state["total"] == 20
    assert state["percent"] == 25.0
    assert state["node"] == "3"


def test_progress_without_prompt_id_uses_current():
    # Older ComfyUI omits prompt_id on progress; attribute to last 'executing'.
    t = ProgressTracker("http://127.0.0.1:8188", "cid")
    t._handle({"type": "execution_start", "data": {"prompt_id": "p2"}})
    t._handle({"type": "progress", "data": {"value": 1, "max": 4}})
    assert t.get("p2")["percent"] == 25.0


def test_progress_success_marks_finished():
    t = ProgressTracker("http://127.0.0.1:8188", "cid")
    t._handle({"type": "execution_start", "data": {"prompt_id": "p3"}})
    t._handle({"type": "execution_success", "data": {"prompt_id": "p3"}})
    assert t.get("p3")["status"] == "finished"
    assert t.get("p3")["percent"] == 100.0


def test_unknown_prompt_returns_none():
    t = ProgressTracker("http://127.0.0.1:8188", "cid")
    assert t.get("never-seen") is None
