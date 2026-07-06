"""Async HTTP client for the ComfyUI REST API.

Wraps every endpoint the MCP server needs in one place so tool implementations
in server.py stay thin. All network I/O is async (httpx.AsyncClient).

Endpoint shapes below were verified directly against ComfyUI's server.py
(routes registered with @routes.get/@routes.post) rather than assumed from
memory, since the API is undocumented/versioned only by the source.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any, Optional

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8188"
DEFAULT_TIMEOUT = 30.0  # seconds, for ordinary request/response calls


class ComfyUIError(Exception):
    """Raised for any ComfyUI API failure. Message is meant to be shown to the agent."""


class ComfyUITimeoutError(ComfyUIError):
    """Raised when polling for job completion exceeds the requested timeout."""


def _base_url() -> str:
    return os.environ.get("COMFYUI_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def _http_timeout() -> float:
    try:
        return float(os.environ.get("COMFYUI_HTTP_TIMEOUT", DEFAULT_TIMEOUT))
    except ValueError:
        return DEFAULT_TIMEOUT


class ComfyUIClient:
    """Thin async wrapper around the ComfyUI HTTP API.

    One instance is created per server process (see server.py lifespan) and
    reused across tool calls so we're not opening a new TCP connection per call.
    """

    def __init__(self, base_url: Optional[str] = None, timeout: Optional[float] = None):
        self.base_url = (base_url or _base_url()).rstrip("/")
        self.timeout = timeout or _http_timeout()
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "ComfyUIClient":
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout)
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _require_client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise ComfyUIError("ComfyUIClient used outside of its async context manager")
        return self._client

    async def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        client = self._require_client()
        try:
            response = await client.request(method, path, **kwargs)
        except httpx.ConnectError as e:
            raise ComfyUIError(
                f"Could not connect to ComfyUI at {self.base_url}. "
                f"Is the ComfyUI server running and reachable? ({e})"
            ) from e
        except httpx.TimeoutException as e:
            raise ComfyUIError(
                f"Request to {path} timed out after {self.timeout}s. "
                "ComfyUI may be busy loading a model -- try again or raise COMFYUI_HTTP_TIMEOUT."
            ) from e

        if response.status_code >= 400:
            raise ComfyUIError(_format_error_body(method, path, response))
        return response

    # ---- Queue / prompt execution -------------------------------------------------

    async def post_prompt(
        self,
        prompt: dict[str, Any],
        client_id: Optional[str] = None,
        extra_data: Optional[dict[str, Any]] = None,
        number: Optional[float] = None,
        front: Optional[bool] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"prompt": prompt}
        if client_id is not None:
            body["client_id"] = client_id
        if extra_data is not None:
            body["extra_data"] = extra_data
        if number is not None:
            body["number"] = number
        if front is not None:
            body["front"] = front
        response = await self._request("POST", "/prompt", json=body)
        return response.json()

    async def get_queue(self) -> dict[str, Any]:
        response = await self._request("GET", "/queue")
        return response.json()

    async def manage_queue(
        self, clear: Optional[bool] = None, delete: Optional[list[str]] = None
    ) -> None:
        body: dict[str, Any] = {}
        if clear is not None:
            body["clear"] = clear
        if delete is not None:
            body["delete"] = delete
        await self._request("POST", "/queue", json=body)

    async def get_history(
        self,
        prompt_id: Optional[str] = None,
        max_items: Optional[int] = None,
        offset: Optional[int] = None,
    ) -> dict[str, Any]:
        if prompt_id:
            response = await self._request("GET", f"/history/{prompt_id}")
        else:
            params: dict[str, Any] = {}
            if max_items is not None:
                params["max_items"] = max_items
            if offset is not None:
                params["offset"] = offset
            response = await self._request("GET", "/history", params=params)
        return response.json()

    async def manage_history(
        self, clear: Optional[bool] = None, delete: Optional[list[str]] = None
    ) -> None:
        body: dict[str, Any] = {}
        if clear is not None:
            body["clear"] = clear
        if delete is not None:
            body["delete"] = delete
        await self._request("POST", "/history", json=body)

    async def interrupt(self, prompt_id: Optional[str] = None) -> None:
        body = {"prompt_id": prompt_id} if prompt_id else {}
        await self._request("POST", "/interrupt", json=body)

    async def free(self, unload_models: bool = False, free_memory: bool = False) -> None:
        await self._request(
            "POST", "/free", json={"unload_models": unload_models, "free_memory": free_memory}
        )

    async def wait_for_completion(
        self, prompt_id: str, timeout: float, poll_interval: float = 1.0
    ) -> dict[str, Any]:
        """Poll /history/{prompt_id} until the job finishes or timeout elapses.

        ComfyUI only writes a history entry once a prompt has finished executing
        (success, error, or interruption) -- there's no dedicated "pending" status
        on this endpoint, so an empty response just means "still running or queued".
        """
        deadline = time.monotonic() + timeout
        while True:
            history = await self.get_history(prompt_id=prompt_id)
            entry = history.get(prompt_id)
            if entry:
                return entry
            if time.monotonic() >= deadline:
                raise ComfyUITimeoutError(
                    f"Timed out after {timeout}s waiting for prompt {prompt_id} to finish. "
                    "Use comfyui_get_queue to check whether it's still running or stuck, "
                    "or comfyui_get_history to poll again later."
                )
            await asyncio.sleep(poll_interval)

    # ---- Files: upload / view -------------------------------------------------

    async def upload_image(
        self,
        image_bytes: bytes,
        filename: str,
        subfolder: str = "",
        image_type: str = "input",
        overwrite: bool = False,
    ) -> dict[str, Any]:
        files = {"image": (filename, image_bytes)}
        data = {
            "type": image_type,
            "subfolder": subfolder,
            "overwrite": "true" if overwrite else "false",
        }
        response = await self._request("POST", "/upload/image", data=data, files=files)
        return response.json()

    async def upload_mask(
        self,
        image_bytes: bytes,
        filename: str,
        original_ref: dict[str, Any],
        subfolder: str = "",
        image_type: str = "input",
        overwrite: bool = False,
    ) -> dict[str, Any]:
        files = {"image": (filename, image_bytes)}
        data = {
            "type": image_type,
            "subfolder": subfolder,
            "overwrite": "true" if overwrite else "false",
            "original_ref": json.dumps(original_ref),
        }
        response = await self._request("POST", "/upload/mask", data=data, files=files)
        return response.json()

    async def view_image(
        self,
        filename: str,
        subfolder: str = "",
        image_type: str = "output",
        channel: Optional[str] = None,
    ) -> tuple[bytes, str]:
        params: dict[str, Any] = {"filename": filename, "type": image_type}
        if subfolder:
            params["subfolder"] = subfolder
        if channel:
            params["channel"] = channel
        response = await self._request("GET", "/view", params=params)
        content_type = response.headers.get("content-type", "image/png")
        return response.content, content_type

    # ---- Introspection -------------------------------------------------

    async def get_object_info(self, node_class: Optional[str] = None) -> dict[str, Any]:
        path = f"/object_info/{node_class}" if node_class else "/object_info"
        response = await self._request("GET", path)
        return response.json()

    async def get_models(self, folder: Optional[str] = None) -> Any:
        path = f"/models/{folder}" if folder else "/models"
        response = await self._request("GET", path)
        return response.json()

    async def get_embeddings(self) -> list[str]:
        response = await self._request("GET", "/embeddings")
        return response.json()

    async def get_system_stats(self) -> dict[str, Any]:
        response = await self._request("GET", "/system_stats")
        return response.json()


def _format_error_body(method: str, path: str, response: httpx.Response) -> str:
    """Turn a ComfyUI error response into an actionable message for the agent."""
    try:
        payload = response.json()
    except (json.JSONDecodeError, ValueError):
        payload = None

    prefix = f"ComfyUI returned {response.status_code} for {method} {path}."

    if isinstance(payload, dict):
        error = payload.get("error")
        node_errors = payload.get("node_errors")
        parts = [prefix]
        if isinstance(error, dict):
            parts.append(f"{error.get('message', error)}")
            if error.get("details"):
                parts.append(f"Details: {error['details']}")
        elif error:
            parts.append(str(error))
        if node_errors:
            parts.append(
                "Node validation errors (fix these in the prompt graph): "
                + json.dumps(node_errors)
            )
        return " ".join(parts)

    if response.status_code == 404:
        return f"{prefix} Resource not found -- check the filename/id/path is correct."
    if response.status_code == 400:
        return f"{prefix} Bad request -- check the payload against the tool's schema."
    return f"{prefix} Body: {response.text[:500]}"
