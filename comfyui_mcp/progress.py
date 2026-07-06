"""Background websocket listener that caches ComfyUI's live progress per prompt.

Between submitting a job and its completion, the polling tools (`wait` /
`comfyui_get_history`) are blind -- they can't say "73% through step 15/20".
ComfyUI publishes that on its `/ws` websocket. We subscribe once for the whole
server process, keep only the latest state per prompt_id in memory, and expose
it through comfyui_get_progress. The websocket is best-effort: if it can't
connect, the HTTP tools are unaffected and progress simply reports "unknown".

Relevant `/ws` message shapes (data envelope):
    {"type": "execution_start", "data": {"prompt_id": ...}}
    {"type": "executing",       "data": {"node": ...|null, "prompt_id": ...}}
    {"type": "progress",        "data": {"value": i, "max": n, "prompt_id"?, "node"?}}
    {"type": "executed",        "data": {"node": ..., "prompt_id": ...}}
    {"type": "execution_success"|"execution_error", "data": {"prompt_id": ...}}

Older ComfyUI builds omit prompt_id on `progress`; we attribute those to the
prompt most recently seen `executing`.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit

logger = logging.getLogger("comfyui_mcp.progress")

# Cap retained prompts so a long-lived server doesn't grow unbounded.
_MAX_TRACKED = 256


def http_to_ws_url(base_url: str, client_id: str) -> str:
    """Derive the ComfyUI websocket URL from its HTTP base URL."""
    parts = urlsplit(base_url)
    scheme = "wss" if parts.scheme == "https" else "ws"
    return urlunsplit((scheme, parts.netloc, "/ws", f"clientId={client_id}", ""))


class ProgressTracker:
    """Owns the /ws connection and the latest-progress-per-prompt cache."""

    def __init__(self, base_url: str, client_id: str):
        self._url = http_to_ws_url(base_url, client_id)
        self._state: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []
        self._current_prompt: Optional[str] = None
        self._task: Optional[asyncio.Task] = None
        self._connected = False

    # ---- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    @property
    def connected(self) -> bool:
        return self._connected

    # ---- reads --------------------------------------------------------------

    def get(self, prompt_id: str) -> Optional[dict[str, Any]]:
        return self._state.get(prompt_id)

    # ---- internals ----------------------------------------------------------

    def _touch(self, prompt_id: str) -> dict[str, Any]:
        entry = self._state.get(prompt_id)
        if entry is None:
            entry = {"prompt_id": prompt_id, "node": None, "step": None, "total": None,
                     "percent": None, "status": "pending"}
            self._state[prompt_id] = entry
            self._order.append(prompt_id)
            while len(self._order) > _MAX_TRACKED:
                evicted = self._order.pop(0)
                self._state.pop(evicted, None)
        return entry

    def _handle(self, message: dict[str, Any]) -> None:
        msg_type = message.get("type")
        data = message.get("data") or {}
        prompt_id = data.get("prompt_id")

        if msg_type == "execution_start" and prompt_id:
            self._current_prompt = prompt_id
            entry = self._touch(prompt_id)
            entry["status"] = "running"
        elif msg_type == "executing":
            if prompt_id:
                self._current_prompt = prompt_id
                entry = self._touch(prompt_id)
                entry["node"] = data.get("node")
                if data.get("node") is None:
                    entry["status"] = "finished"
        elif msg_type == "progress":
            pid = prompt_id or self._current_prompt
            if pid:
                entry = self._touch(pid)
                value, maximum = data.get("value"), data.get("max")
                entry["step"] = value
                entry["total"] = maximum
                if isinstance(value, (int, float)) and isinstance(maximum, (int, float)) and maximum:
                    entry["percent"] = round(100.0 * value / maximum, 1)
                if data.get("node") is not None:
                    entry["node"] = data.get("node")
                entry["status"] = "running"
        elif msg_type in ("execution_success", "execution_cached") and prompt_id:
            entry = self._touch(prompt_id)
            entry["status"] = "finished"
            entry["percent"] = 100.0
        elif msg_type == "execution_error" and prompt_id:
            entry = self._touch(prompt_id)
            entry["status"] = "error"

    async def _run(self) -> None:
        """Connect and re-connect to the websocket, handling messages forever."""
        try:
            import websockets  # imported lazily so the dep is optional at import time
        except ImportError:
            logger.warning(
                "websockets not installed; comfyui_get_progress will report 'unknown'. "
                "Install it (pip install websockets) to enable live progress."
            )
            return

        backoff = 1.0
        while True:
            try:
                async with websockets.connect(self._url, max_size=None) as ws:
                    self._connected = True
                    backoff = 1.0
                    async for raw in ws:
                        if isinstance(raw, bytes):
                            continue  # binary previews -- ignore
                        try:
                            self._handle(json.loads(raw))
                        except (json.JSONDecodeError, KeyError, TypeError):
                            continue
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 -- best-effort; never crash the server
                self._connected = False
                logger.debug("ComfyUI websocket disconnected (%s); retrying in %.0fs", e, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30.0)
