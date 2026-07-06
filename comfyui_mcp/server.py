#!/usr/bin/env python3
"""MCP server for ComfyUI.

Exposes ComfyUI's HTTP API (workflow queueing, history, image upload/view,
node/model introspection, queue and memory management) as MCP tools, plus one
high-level convenience tool (comfyui_generate_image) that assembles a standard
text-to-image graph so an agent doesn't have to hand-build a ComfyUI node graph
for the common case.

Connects to a single ComfyUI instance over HTTP. Configure with:
    COMFYUI_BASE_URL     default: http://127.0.0.1:8188
    COMFYUI_HTTP_TIMEOUT default: 30 (seconds, per-request; not the job-wait timeout)

Run directly for local (stdio) use:
    python server.py
"""

from __future__ import annotations

import json
import logging
import sys
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Optional

# Make the package-style imports below work even when this file is launched
# directly (`python .../comfyui_mcp/server.py`, which is what MCP client
# configs typically do). Running a script that way puts only its own
# directory on sys.path, not the project root, so `import comfyui_mcp.x`
# would otherwise fail with "No module named 'comfyui_mcp'".
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _load_dotenv(path: Path) -> None:
    """Load KEY=VALUE lines from a .env file into os.environ.

    Real environment variables win over .env values. Minimal parser (no
    python-dotenv dependency): skips blanks/comments, strips optional quotes.
    """
    import os

    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


# The README documents .env configuration; without this, that file was never read.
_load_dotenv(_PROJECT_ROOT / ".env")

from mcp.server.fastmcp import Context, FastMCP, Image
from pydantic import BaseModel, ConfigDict, Field, field_validator

from comfyui_mcp import config
from comfyui_mcp.client import ComfyUIClient, ComfyUIError, ComfyUITimeoutError
from comfyui_mcp.lora_meta import SafetensorsError, read_safetensors_metadata, summarize_lora_metadata
from comfyui_mcp.progress import ProgressTracker
from comfyui_mcp.templates import TemplateError, list_templates, render_template
from comfyui_mcp.workflows import build_txt2img_graph

# stdio servers must never write to stdout except for protocol frames -- log to stderr.
logging.basicConfig(level=logging.INFO, stream=sys.stderr)
logger = logging.getLogger("comfyui_mcp")


# ---------------------------------------------------------------------------
# Lifespan: one shared ComfyUIClient (one httpx connection pool) for the process
# ---------------------------------------------------------------------------

# A single client_id shared across prompt submissions from this server process.
# ComfyUI uses this to tag jobs in extra_data; it doesn't need to be unique per
# call, just stable enough to identify "this MCP server" as a submitter. Defined
# before the lifespan so the websocket progress subscription reuses the same id
# ComfyUI attributes our jobs to.
_SERVER_CLIENT_ID = str(uuid.uuid4())


@dataclass
class AppContext:
    client: ComfyUIClient
    progress: ProgressTracker


@asynccontextmanager
async def app_lifespan(server: FastMCP) -> AsyncIterator[AppContext]:
    async with ComfyUIClient() as client:
        tracker = ProgressTracker(client.base_url, _SERVER_CLIENT_ID)
        tracker.start()
        try:
            yield AppContext(client=client, progress=tracker)
        finally:
            await tracker.stop()


mcp = FastMCP("comfyui_mcp", lifespan=app_lifespan)


def _client(ctx: Context) -> ComfyUIClient:
    return ctx.request_context.lifespan_context.client


def _progress(ctx: Context) -> ProgressTracker:
    return ctx.request_context.lifespan_context.progress


def _json(data: Any) -> str:
    return json.dumps(data, indent=2, default=str)


async def _run(coro, error_prefix: str) -> Any:
    """Run a client call, turning ComfyUIError/timeouts into a plain error string
    instead of letting exceptions propagate as protocol-level failures."""
    try:
        return await coro
    except ComfyUITimeoutError as e:
        return {"error": str(e)}
    except ComfyUIError as e:
        return {"error": f"{error_prefix}: {e}"}


# ---------------------------------------------------------------------------
# Shared helpers for summarizing large ComfyUI responses (context management)
# ---------------------------------------------------------------------------

def _summarize_queue_item(item: list[Any]) -> dict[str, Any]:
    """Reduce a raw /queue item ([number, prompt_id, prompt, extra_data, ...])
    to the fields an agent actually needs, dropping the embedded node graph."""
    number = item[0] if len(item) > 0 else None
    prompt_id = item[1] if len(item) > 1 else None
    prompt = item[2] if len(item) > 2 else None
    extra_data = item[3] if len(item) > 3 else {}
    return {
        "prompt_id": prompt_id,
        "number": number,
        "node_count": len(prompt) if isinstance(prompt, dict) else None,
        "client_id": (extra_data or {}).get("client_id"),
    }


def _summarize_history_entry(prompt_id: str, entry: dict[str, Any]) -> dict[str, Any]:
    status = entry.get("status", {})
    return {
        "prompt_id": prompt_id,
        "status_str": status.get("status_str"),
        "completed": status.get("completed"),
        "outputs": entry.get("outputs", {}),
    }


def _extract_output_images(outputs: dict[str, Any]) -> list[dict[str, str]]:
    """Pull {filename, subfolder, type} image refs out of a history entry's outputs."""
    images: list[dict[str, str]] = []
    for _node_id, node_output in (outputs or {}).items():
        if not isinstance(node_output, dict):
            continue
        for img in node_output.get("images", []) or []:
            if isinstance(img, dict) and "filename" in img:
                images.append(
                    {
                        "filename": img["filename"],
                        "subfolder": img.get("subfolder", ""),
                        "type": img.get("type", "output"),
                    }
                )
    return images


# ---------------------------------------------------------------------------
# Tool: comfyui_generate_image (high-level workflow convenience)
# ---------------------------------------------------------------------------

class GenerateImageInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True, extra="forbid")

    checkpoint: str = Field(
        ...,
        description=(
            "Checkpoint filename to load, exactly as ComfyUI reports it "
            "(e.g. 'v1-5-pruned-emaonly.safetensors'). Call comfyui_list_models "
            "with folder='checkpoints' first if you don't know the available names."
        ),
        min_length=1,
    )
    positive_prompt: str = Field(..., description="Positive text prompt.", min_length=1)
    negative_prompt: str = Field(default="", description="Negative text prompt. Empty string for none.")
    width: int = Field(default=512, description="Image width in pixels.", ge=64, le=8192)
    height: int = Field(default=512, description="Image height in pixels.", ge=64, le=8192)
    steps: int = Field(default=20, description="Sampling steps.", ge=1, le=150)
    cfg: float = Field(default=8.0, description="Classifier-free guidance scale.", ge=0, le=30)
    sampler_name: str = Field(
        default="euler",
        description="Sampler name (e.g. 'euler', 'dpmpp_2m'). See comfyui_get_node_info(node_class='KSampler') for the full list your install supports.",
    )
    scheduler: str = Field(
        default="normal",
        description="Scheduler name (e.g. 'normal', 'karras'). See comfyui_get_node_info(node_class='KSampler') for the full list.",
    )
    seed: Optional[int] = Field(default=None, description="Seed. Omit/null for a random seed.", ge=0, le=2**63 - 1)
    batch_size: int = Field(default=1, description="Number of images to generate in one job.", ge=1, le=8)
    denoise: float = Field(default=1.0, description="Denoise strength (1.0 = full generation from noise).", ge=0, le=1)
    filename_prefix: str = Field(default="ComfyUI", description="Prefix for saved output filenames.")
    wait: bool = Field(default=True, description="Block until the job finishes (recommended). If false, returns immediately with a prompt_id to poll via comfyui_get_history.")
    timeout: int = Field(default=180, description="Max seconds to wait for completion when wait=true.", ge=1, le=1800)


@mcp.tool(
    name="comfyui_generate_image",
    annotations={
        "title": "Generate an image with ComfyUI (text-to-image)",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
)
async def comfyui_generate_image(params: GenerateImageInput, ctx: Context) -> str:
    """Generate an image from a text prompt using a standard txt2img graph.

    This builds the common checkpoint-loader -> CLIP-encode -> empty-latent ->
    KSampler -> VAE-decode -> save-image graph internally and submits it to
    ComfyUI's queue. Use this for straightforward text-to-image requests. For
    anything ComfyUI can't express as a simple txt2img call (img2img, ControlNet,
    LoRA stacks, upscaling pipelines, custom node graphs), export a workflow
    from the ComfyUI UI as API format and use comfyui_queue_prompt instead.

    Args:
        params (GenerateImageInput): checkpoint, positive_prompt, negative_prompt,
            width, height, steps, cfg, sampler_name, scheduler, seed, batch_size,
            denoise, filename_prefix, wait, timeout.

    Returns:
        str: JSON object.

        If wait=true and the job completes:
        {
          "prompt_id": str,
          "status": "success" | "error",
          "images": [{"filename": str, "subfolder": str, "type": str}, ...]
        }
        Call comfyui_view_image with one of the entries in "images" to actually
        see the picture -- this tool does not return image bytes inline.

        If wait=false:
        {"prompt_id": str, "number": float, "queued": true}

        On failure: {"error": str}

    Examples:
        - Use when: "Generate a picture of a lighthouse at sunset" -> checkpoint
          + positive_prompt="lighthouse at sunset, dramatic lighting"
        - Don't use when: the user wants to modify an existing image (upload it
          and use comfyui_queue_prompt with an img2img graph instead)

    Error Handling:
        - Returns {"error": "..."} with ComfyUI's node_errors if the checkpoint
          name or a sampler/scheduler value is invalid.
        - Returns {"error": "Timed out ..."} if wait=true and the job doesn't
          finish within `timeout` seconds -- the job is still running in ComfyUI;
          poll comfyui_get_history(prompt_id=...) to check on it later.
    """
    client = _client(ctx)
    graph = build_txt2img_graph(
        checkpoint=params.checkpoint,
        positive_prompt=params.positive_prompt,
        negative_prompt=params.negative_prompt,
        width=params.width,
        height=params.height,
        steps=params.steps,
        cfg=params.cfg,
        sampler_name=params.sampler_name,
        scheduler=params.scheduler,
        seed=params.seed,
        batch_size=params.batch_size,
        denoise=params.denoise,
        filename_prefix=params.filename_prefix,
    )

    try:
        submitted = await client.post_prompt(graph, client_id=_SERVER_CLIENT_ID)
    except ComfyUIError as e:
        return _json({"error": f"Failed to queue image generation: {e}"})

    prompt_id = submitted.get("prompt_id")
    if submitted.get("node_errors"):
        return _json({"error": "Graph validation failed", "node_errors": submitted["node_errors"]})

    if not params.wait:
        return _json({"prompt_id": prompt_id, "number": submitted.get("number"), "queued": True})

    try:
        entry = await client.wait_for_completion(prompt_id, timeout=params.timeout)
    except ComfyUITimeoutError as e:
        return _json({"error": str(e), "prompt_id": prompt_id})

    status = entry.get("status", {})
    images = _extract_output_images(entry.get("outputs", {}))
    return _json(
        {
            "prompt_id": prompt_id,
            "status": status.get("status_str", "unknown"),
            "images": images,
        }
    )


# ---------------------------------------------------------------------------
# Tool: comfyui_queue_prompt (raw graph submission -- full API coverage)
# ---------------------------------------------------------------------------

class QueuePromptInput(BaseModel):
    model_config = ConfigDict(validate_assignment=True, extra="forbid")

    prompt: dict[str, Any] = Field(
        ...,
        description=(
            "Full ComfyUI API-format node graph, e.g. exported from the ComfyUI "
            "web UI via 'Save (API Format)'. A dict mapping node id (string) to "
            "{'class_type': str, 'inputs': {...}}. A JSON string of the same "
            "object is also accepted and parsed."
        ),
    )
    client_id: Optional[str] = Field(default=None, description="Client id to tag this job with. Defaults to this server's shared id if omitted.")

    @field_validator("prompt", mode="before")
    @classmethod
    def _coerce_prompt(cls, value: Any) -> Any:
        """Accept a JSON string for `prompt`, not just a dict.

        Some clients serialize nested tool arguments to strings when batching
        several submits in one message; parsing defensively here turns what was
        a validation failure into a successful submit.
        """
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError as e:
                raise ValueError(f"prompt was a string but not valid JSON: {e}") from e
        return value
    extra_data: Optional[dict[str, Any]] = Field(default=None, description="Extra metadata to attach to the job (advanced; usually leave unset).")
    number: Optional[float] = Field(default=None, description="Explicit queue priority number (advanced; usually leave unset).")
    front: bool = Field(default=False, description="If true, insert at the front of the queue instead of the back.")
    wait: bool = Field(default=False, description="Block until the job finishes and return its outputs.")
    timeout: int = Field(default=180, description="Max seconds to wait when wait=true.", ge=1, le=1800)


@mcp.tool(
    name="comfyui_queue_prompt",
    annotations={
        "title": "Submit a raw ComfyUI workflow graph to the queue",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
)
async def comfyui_queue_prompt(params: QueuePromptInput, ctx: Context) -> str:
    """Submit an arbitrary ComfyUI API-format workflow graph to the execution queue.

    Use this for anything comfyui_generate_image can't express: img2img, inpainting,
    ControlNet, LoRA stacks, upscaling chains, or any custom node graph. The graph
    must be in ComfyUI's "API format" (node id -> {class_type, inputs}), the same
    JSON produced by the ComfyUI web UI's "Save (API Format)" export -- not the
    UI's regular workflow JSON, which has a different shape.

    Args:
        params (QueuePromptInput): prompt (the graph), client_id, extra_data,
            number, front, wait, timeout.

    Returns:
        str: JSON object.

        If wait=false (default):
        {"prompt_id": str, "number": float, "node_errors": {}}

        If wait=true and the job completes:
        {"prompt_id": str, "status": "success"|"error", "outputs": {<node_id>: {...}}}

        On validation failure: {"error": str, "node_errors": {<node_id>: [...]}}

    Examples:
        - Use when: the user pastes/uploads a ComfyUI API-format JSON workflow
          and asks to run it.
        - Don't use when: the request is a plain text-to-image ask -- use
          comfyui_generate_image instead, it's simpler and doesn't require
          hand-building a graph.

    Error Handling:
        - node_errors keys are the offending node ids; each value lists the
          specific input(s) that failed validation (e.g. an unknown ckpt_name).
          Fix the graph and resubmit.
        - If wait=true and the job doesn't finish in time, returns an error but
          the job keeps running in ComfyUI -- poll comfyui_get_history with the
          returned prompt_id.
    """
    client = _client(ctx)
    client_id = params.client_id or _SERVER_CLIENT_ID
    try:
        submitted = await client.post_prompt(
            params.prompt,
            client_id=client_id,
            extra_data=params.extra_data,
            number=params.number,
            front=params.front or None,
        )
    except ComfyUIError as e:
        return _json({"error": str(e)})

    prompt_id = submitted.get("prompt_id")
    if submitted.get("node_errors"):
        return _json({"error": "Graph validation failed", "node_errors": submitted["node_errors"], "prompt_id": prompt_id})

    if not params.wait:
        return _json(submitted)

    try:
        entry = await client.wait_for_completion(prompt_id, timeout=params.timeout)
    except ComfyUITimeoutError as e:
        return _json({"error": str(e), "prompt_id": prompt_id})

    status = entry.get("status", {})
    return _json(
        {
            "prompt_id": prompt_id,
            "status": status.get("status_str", "unknown"),
            "outputs": entry.get("outputs", {}),
        }
    )


# ---------------------------------------------------------------------------
# Tool: comfyui_get_queue
# ---------------------------------------------------------------------------

class GetQueueInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: bool = Field(
        default=True,
        description="If true (default), return condensed entries (prompt_id/number/node_count). If false, return ComfyUI's raw queue payload including full node graphs.",
    )


@mcp.tool(
    name="comfyui_get_queue",
    annotations={
        "title": "Get the current ComfyUI execution queue",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def comfyui_get_queue(params: GetQueueInput, ctx: Context) -> str:
    """List currently running and pending jobs in the ComfyUI queue.

    Args:
        params (GetQueueInput): summary (default true -- condensed output).

    Returns:
        str: JSON object:
        {
          "running": [{"prompt_id": str, "number": float, "node_count": int|null, "client_id": str|null}, ...],
          "pending": [... same shape ...]
        }
        With summary=false, "running"/"pending" are ComfyUI's raw item arrays
        instead (each item includes the full node graph -- large).

    Examples:
        - Use when: "is anything still generating?" or "how many jobs are queued?"
        - Don't use when: you already have a prompt_id and want its result --
          use comfyui_get_history instead.
    """
    client = _client(ctx)
    result = await _run(client.get_queue(), "Failed to get queue")
    if isinstance(result, dict) and "error" in result:
        return _json(result)

    if not params.summary:
        return _json({"running": result.get("queue_running", []), "pending": result.get("queue_pending", [])})

    return _json(
        {
            "running": [_summarize_queue_item(i) for i in result.get("queue_running", [])],
            "pending": [_summarize_queue_item(i) for i in result.get("queue_pending", [])],
        }
    )


# ---------------------------------------------------------------------------
# Tool: comfyui_manage_queue
# ---------------------------------------------------------------------------

class ManageQueueInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clear: bool = Field(default=False, description="If true, remove all pending (not yet running) jobs from the queue.")
    delete: Optional[list[str]] = Field(default=None, description="Specific pending prompt_ids to remove from the queue.")


@mcp.tool(
    name="comfyui_manage_queue",
    annotations={
        "title": "Clear or remove pending jobs from the ComfyUI queue",
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def comfyui_manage_queue(params: ManageQueueInput, ctx: Context) -> str:
    """Clear the pending queue entirely, or remove specific pending jobs by id.

    This only affects jobs that haven't started running yet. To stop a job
    that is currently executing, use comfyui_interrupt instead.

    Args:
        params (ManageQueueInput): clear (wipe all pending jobs), delete (list
            of specific pending prompt_ids to remove). At least one should be set.

    Returns:
        str: JSON {"ok": true} on success, or {"error": str} on failure.

    Examples:
        - Use when: "cancel everything I haven't started yet" -> clear=true
        - Use when: "remove job <id> from the queue" -> delete=["<id>"]
        - Don't use when: you want to stop the job that's running right now --
          use comfyui_interrupt.
    """
    if not params.clear and not params.delete:
        return _json({"error": "Specify clear=true and/or a delete list of prompt_ids -- nothing to do otherwise."})
    client = _client(ctx)
    result = await _run(
        client.manage_queue(clear=params.clear or None, delete=params.delete), "Failed to manage queue"
    )
    if isinstance(result, dict) and "error" in result:
        return _json(result)
    return _json({"ok": True})


# ---------------------------------------------------------------------------
# Tool: comfyui_get_history
# ---------------------------------------------------------------------------

class GetHistoryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_id: Optional[str] = Field(default=None, description="Specific prompt_id to fetch. Omit to list recent history instead.")
    max_items: Optional[int] = Field(default=20, description="Max recent history entries to return when prompt_id is omitted.", ge=1, le=500)
    offset: Optional[int] = Field(default=None, description="Offset into history when prompt_id is omitted (ComfyUI orders history newest-first internally).")
    summary: bool = Field(default=True, description="If true (default), strip each entry down to status + outputs. If false, include the full stored node graph too.")


@mcp.tool(
    name="comfyui_get_history",
    annotations={
        "title": "Get ComfyUI job history / results",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def comfyui_get_history(params: GetHistoryInput, ctx: Context) -> str:
    """Look up the result of a specific job, or list recent finished jobs.

    A job only appears here once it has finished (succeeded, failed, or was
    interrupted) -- while it's still running or queued, check comfyui_get_queue
    instead. comfyui_generate_image and comfyui_queue_prompt can wait for
    completion themselves (wait=true); use this tool to check back later on a
    job you submitted with wait=false, or to browse recent generations.

    Args:
        params (GetHistoryInput): prompt_id, max_items, offset, summary.

    Returns:
        str: JSON object.

        With prompt_id set:
        {"prompt_id": str, "status_str": "success"|"error", "completed": bool,
         "outputs": {<node_id>: {...}}}
        or {"error": "not found"} if it's not in history (still running/queued,
        or an unknown id).

        Without prompt_id: {"count": int, "entries": [<same shape as above>, ...]}

    Examples:
        - Use when: "did prompt <id> finish?" -> prompt_id=<id>
        - Use when: "what have I generated recently?" -> leave prompt_id unset
        - Don't use when: you need to know if a job is still in progress right
          now -- use comfyui_get_queue.
    """
    client = _client(ctx)

    if params.prompt_id:
        result = await _run(client.get_history(prompt_id=params.prompt_id), "Failed to get history")
        if isinstance(result, dict) and "error" in result and "prompt_id" not in result:
            return _json(result)
        entry = result.get(params.prompt_id)
        if not entry:
            return _json({"error": f"No history for prompt_id {params.prompt_id} yet -- it may still be running/queued (check comfyui_get_queue) or the id may be wrong."})
        if params.summary:
            return _json(_summarize_history_entry(params.prompt_id, entry))
        return _json({params.prompt_id: entry})

    result = await _run(
        client.get_history(max_items=params.max_items, offset=params.offset), "Failed to get history"
    )
    if isinstance(result, dict) and "error" in result and len(result) == 1:
        return _json(result)

    entries = []
    for pid, entry in result.items():
        entries.append(_summarize_history_entry(pid, entry) if params.summary else {pid: entry})
    return _json({"count": len(entries), "entries": entries})


# ---------------------------------------------------------------------------
# Tool: comfyui_manage_history
# ---------------------------------------------------------------------------

class ManageHistoryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clear: bool = Field(default=False, description="If true, wipe all history entries.")
    delete: Optional[list[str]] = Field(default=None, description="Specific prompt_ids to remove from history.")


@mcp.tool(
    name="comfyui_manage_history",
    annotations={
        "title": "Clear or remove entries from ComfyUI job history",
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def comfyui_manage_history(params: ManageHistoryInput, ctx: Context) -> str:
    """Clear all job history, or remove specific entries by prompt_id.

    This only removes ComfyUI's in-memory record of the job (and the ability
    to look it up via comfyui_get_history) -- it does not delete any saved
    output image files from disk.

    Args:
        params (ManageHistoryInput): clear, delete (list of prompt_ids).

    Returns:
        str: JSON {"ok": true} on success, or {"error": str} on failure.
    """
    if not params.clear and not params.delete:
        return _json({"error": "Specify clear=true and/or a delete list of prompt_ids -- nothing to do otherwise."})
    client = _client(ctx)
    result = await _run(
        client.manage_history(clear=params.clear or None, delete=params.delete), "Failed to manage history"
    )
    if isinstance(result, dict) and "error" in result:
        return _json(result)
    return _json({"ok": True})


# ---------------------------------------------------------------------------
# Tool: comfyui_interrupt
# ---------------------------------------------------------------------------

class InterruptInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_id: Optional[str] = Field(default=None, description="Interrupt only this prompt if it's the one currently running. Omit to interrupt whatever is running right now, regardless of id.")


@mcp.tool(
    name="comfyui_interrupt",
    annotations={
        "title": "Stop the currently running ComfyUI job",
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def comfyui_interrupt(params: InterruptInput, ctx: Context) -> str:
    """Stop the job that is currently executing.

    Args:
        params (InterruptInput): prompt_id (optional targeted interrupt).

    Returns:
        str: JSON {"ok": true} -- note ComfyUI returns success even if nothing
        was running, or if prompt_id wasn't the one currently running (it's a
        no-op in that case, not an error).

    Examples:
        - Use when: "stop the current generation" -> leave prompt_id unset
        - Use when: "stop job <id> if it's running" -> prompt_id=<id>
        - Don't use when: you want to remove a job that hasn't started yet --
          use comfyui_manage_queue(delete=[...]) instead.
    """
    client = _client(ctx)
    result = await _run(client.interrupt(prompt_id=params.prompt_id), "Failed to interrupt")
    if isinstance(result, dict) and "error" in result:
        return _json(result)
    return _json({"ok": True})


# ---------------------------------------------------------------------------
# Tool: comfyui_free_memory
# ---------------------------------------------------------------------------

class FreeMemoryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    unload_models: bool = Field(default=True, description="Unload currently loaded model weights from VRAM.")
    free_memory: bool = Field(default=True, description="Free cached memory/activations in addition to unloading models.")


@mcp.tool(
    name="comfyui_free_memory",
    annotations={
        "title": "Unload models / free ComfyUI memory",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def comfyui_free_memory(params: FreeMemoryInput, ctx: Context) -> str:
    """Unload loaded model weights and/or free cached VRAM/RAM.

    Useful between generations when switching checkpoints, or to reclaim GPU
    memory for another application without restarting ComfyUI.

    Args:
        params (FreeMemoryInput): unload_models, free_memory (both default true).

    Returns:
        str: JSON {"ok": true} on success, or {"error": str} on failure.
    """
    client = _client(ctx)
    result = await _run(
        client.free(unload_models=params.unload_models, free_memory=params.free_memory),
        "Failed to free memory",
    )
    if isinstance(result, dict) and "error" in result:
        return _json(result)
    return _json({"ok": True})


# ---------------------------------------------------------------------------
# Tool: comfyui_upload_image
# ---------------------------------------------------------------------------

class ImageUploadType(str, Enum):
    INPUT = "input"
    OUTPUT = "output"
    TEMP = "temp"


class UploadImageInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_base64: str = Field(..., description="Base64-encoded image bytes (no data: URI prefix).", min_length=1)
    filename: str = Field(..., description="Filename to save as, including extension (e.g. 'reference.png').", min_length=1)
    subfolder: str = Field(default="", description="Subfolder under the target type's directory.")
    type: ImageUploadType = Field(default=ImageUploadType.INPUT, description="Which ComfyUI directory to save into.")
    overwrite: bool = Field(default=False, description="If true, overwrite an existing file with the same name instead of auto-renaming.")


@mcp.tool(
    name="comfyui_upload_image",
    annotations={
        "title": "Upload an image to ComfyUI",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
)
async def comfyui_upload_image(params: UploadImageInput, ctx: Context) -> str:
    """Upload an image into ComfyUI so a workflow (img2img, ControlNet, etc.) can reference it.

    After uploading, reference the returned filename/subfolder/type in a
    LoadImage node's inputs within a graph passed to comfyui_queue_prompt.

    Args:
        params (UploadImageInput): image_base64, filename, subfolder, type, overwrite.

    Returns:
        str: JSON {"name": str, "subfolder": str, "type": str} with the actual
        saved filename (may differ from the requested one if a file with that
        name already existed and overwrite=false), or {"error": str}.

    Examples:
        - Use when: "use this photo as the base for img2img" -> upload it here
          first, then reference it in a LoadImage node.
        - Don't use when: uploading a mask paired with an existing image --
          use comfyui_upload_mask instead so ComfyUI keeps the alpha/original
          linkage intact.
    """
    import base64

    try:
        image_bytes = base64.b64decode(params.image_base64, validate=True)
    except Exception as e:
        return _json({"error": f"image_base64 is not valid base64: {e}"})

    client = _client(ctx)
    result = await _run(
        client.upload_image(
            image_bytes,
            filename=params.filename,
            subfolder=params.subfolder,
            image_type=params.type.value,
            overwrite=params.overwrite,
        ),
        "Failed to upload image",
    )
    return _json(result)


# ---------------------------------------------------------------------------
# Tool: comfyui_upload_mask
# ---------------------------------------------------------------------------

class UploadMaskInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_base64: str = Field(..., description="Base64-encoded mask image bytes (no data: URI prefix). Alpha channel is used as the mask.", min_length=1)
    filename: str = Field(..., description="Filename to save the mask as.", min_length=1)
    original_filename: str = Field(..., description="Filename of the reference image this mask belongs to (as previously uploaded/generated).")
    original_subfolder: str = Field(default="", description="Subfolder of the reference image.")
    original_type: ImageUploadType = Field(default=ImageUploadType.INPUT, description="Directory type of the reference image.")
    subfolder: str = Field(default="", description="Subfolder to save the mask under.")
    type: ImageUploadType = Field(default=ImageUploadType.INPUT, description="Directory type to save the mask into.")
    overwrite: bool = Field(default=False, description="If true, overwrite an existing mask file with the same name.")


@mcp.tool(
    name="comfyui_upload_mask",
    annotations={
        "title": "Upload a mask paired with a reference image",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
)
async def comfyui_upload_mask(params: UploadMaskInput, ctx: Context) -> str:
    """Upload an inpainting mask associated with an existing reference image.

    Use for inpainting workflows: upload the base image first with
    comfyui_upload_image, then upload its mask here referencing that same
    filename/subfolder/type.

    Args:
        params (UploadMaskInput): image_base64, filename, original_filename,
            original_subfolder, original_type, subfolder, type, overwrite.

    Returns:
        str: JSON {"name": str, "subfolder": str, "type": str} on success,
        or {"error": str} on failure (e.g. the original reference image wasn't found).
    """
    import base64

    try:
        image_bytes = base64.b64decode(params.image_base64, validate=True)
    except Exception as e:
        return _json({"error": f"image_base64 is not valid base64: {e}"})

    client = _client(ctx)
    original_ref = {
        "filename": params.original_filename,
        "subfolder": params.original_subfolder,
        "type": params.original_type.value,
    }
    result = await _run(
        client.upload_mask(
            image_bytes,
            filename=params.filename,
            original_ref=original_ref,
            subfolder=params.subfolder,
            image_type=params.type.value,
            overwrite=params.overwrite,
        ),
        "Failed to upload mask",
    )
    return _json(result)


# ---------------------------------------------------------------------------
# Tool: comfyui_view_image
# ---------------------------------------------------------------------------

class ViewImageInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str = Field(..., description="Filename as reported by comfyui_generate_image/comfyui_get_history outputs, or comfyui_upload_image.", min_length=1)
    subfolder: str = Field(default="", description="Subfolder, if any.")
    type: ImageUploadType = Field(default=ImageUploadType.OUTPUT, description="Which directory the file lives in.")
    max_dim: Optional[int] = Field(
        default=None,
        description=(
            "If set, downscale so the longest side is at most this many pixels "
            "before returning -- a cheap thumbnail for QA. Omit for full resolution. "
            "Requires Pillow; ignored with a note if it isn't installed."
        ),
        ge=16,
        le=8192,
    )


@mcp.tool(
    name="comfyui_view_image",
    annotations={
        "title": "Fetch an image from ComfyUI",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def comfyui_view_image(params: ViewImageInput, ctx: Context) -> Image:
    """Fetch an actual image (generated output, uploaded input, or temp preview) from ComfyUI.

    This is the only tool that returns real image bytes -- other tools only
    return filename/subfolder/type references, to avoid flooding the
    conversation with base64 data for images nobody asked to see.

    Note: the declared return type is Image, but on failure this returns a
    plain JSON error string instead -- FastMCP doesn't enforce structured
    output validation for Image (it has no derivable schema), so this is safe.

    Args:
        params (ViewImageInput): filename, subfolder, type.

    Returns:
        Image: the image content, displayable directly.
        On failure, returns a JSON string {"error": str} instead (e.g. file not found).
    """
    client = _client(ctx)
    try:
        data, content_type = await client.view_image(
            filename=params.filename, subfolder=params.subfolder, image_type=params.type.value
        )
    except ComfyUIError as e:
        return _json({"error": f"Failed to fetch image: {e}"})  # type: ignore[return-value]

    fmt = content_type.split("/")[-1] if "/" in content_type else "png"

    if params.max_dim is not None:
        data, fmt = _downscale_image(data, params.max_dim, fmt)

    return Image(data=data, format=fmt)


def _downscale_image(data: bytes, max_dim: int, fmt: str) -> tuple[bytes, str]:
    """Downscale image bytes so the longest side <= max_dim. No-op if Pillow is
    missing or the image is already small enough; returns (bytes, format)."""
    try:
        import io

        from PIL import Image as PILImage
    except ImportError:
        logger.warning("Pillow not installed; returning full-resolution image (max_dim ignored).")
        return data, fmt

    try:
        with PILImage.open(io.BytesIO(data)) as img:
            width, height = img.size
            if max(width, height) <= max_dim:
                return data, fmt
            img.thumbnail((max_dim, max_dim), PILImage.LANCZOS)
            # Re-encode as PNG (lossless, always supported); RGBA-safe.
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue(), "png"
    except Exception as e:  # noqa: BLE001 -- never fail the fetch over a resize
        logger.warning("Could not downscale image (%s); returning full resolution.", e)
        return data, fmt


# ---------------------------------------------------------------------------
# Tool: comfyui_get_node_info
# ---------------------------------------------------------------------------

class GetNodeInfoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_class: Optional[str] = Field(default=None, description="Exact node class name (e.g. 'KSampler', 'CheckpointLoaderSimple') to get full input/output schema for.")
    search: Optional[str] = Field(default=None, description="Case-insensitive substring to filter node class/display names by, when node_class is omitted.")
    limit: int = Field(default=50, description="Max nodes to return when listing (node_class not set).", ge=1, le=500)
    offset: int = Field(default=0, description="Offset into the (sorted) node list when listing.", ge=0)


@mcp.tool(
    name="comfyui_get_node_info",
    annotations={
        "title": "Get ComfyUI node type information",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def comfyui_get_node_info(params: GetNodeInfoInput, ctx: Context) -> str:
    """Look up ComfyUI node types: their class names, categories, and input/output schemas.

    This is how to discover valid values for building a custom graph for
    comfyui_queue_prompt -- e.g. what inputs KSampler takes, or which samplers/
    schedulers are valid literal choices for it. The full node registry
    (`node_class` and `search` both omitted) is large, so it's paginated and
    returned as a lightweight index by default -- pass node_class for full detail
    on one node.

    Args:
        params (GetNodeInfoInput): node_class (exact match, full detail),
            search (substring filter, lightweight listing), limit, offset.

    Returns:
        str: JSON object.

        With node_class set:
        {"name": str, "display_name": str, "category": str,
         "input": {...ComfyUI's raw INPUT_TYPES...}, "output": [...], "output_name": [...]}
        or {"error": "not found"} if the class name doesn't exist.

        Otherwise (listing, optionally filtered by search):
        {"total": int, "count": int, "offset": int, "has_more": bool,
         "nodes": [{"name": str, "display_name": str, "category": str}, ...]}

    Examples:
        - Use when: "what samplers does KSampler support?" -> node_class="KSampler",
          then read input.required.sampler_name (a list of valid literals).
        - Use when: "find upscale-related nodes" -> search="upscale"
        - Don't use when: you just want available checkpoint/LoRA filenames --
          use comfyui_list_models instead, it's much lighter weight.
    """
    client = _client(ctx)

    if params.node_class:
        result = await _run(client.get_object_info(node_class=params.node_class), "Failed to get node info")
        if isinstance(result, dict) and "error" in result:
            return _json(result)
        info = result.get(params.node_class)
        if not info:
            return _json({"error": f"No node class named '{params.node_class}'. Try comfyui_get_node_info(search='...') to find the right name."})
        return _json(
            {
                "name": info.get("name"),
                "display_name": info.get("display_name"),
                "category": info.get("category"),
                "input": info.get("input"),
                "output": info.get("output"),
                "output_name": info.get("output_name"),
                "description": info.get("description"),
            }
        )

    result = await _run(client.get_object_info(), "Failed to get node info")
    if isinstance(result, dict) and "error" in result:
        return _json(result)

    all_nodes = [
        {"name": name, "display_name": info.get("display_name") or name, "category": info.get("category") or ""}
        for name, info in result.items()
    ]
    if params.search:
        needle = params.search.lower()
        all_nodes = [
            n for n in all_nodes if needle in n["name"].lower() or needle in n["display_name"].lower()
        ]
    all_nodes.sort(key=lambda n: n["name"])

    total = len(all_nodes)
    page = all_nodes[params.offset : params.offset + params.limit]
    return _json(
        {
            "total": total,
            "count": len(page),
            "offset": params.offset,
            "has_more": params.offset + len(page) < total,
            "nodes": page,
        }
    )


# ---------------------------------------------------------------------------
# Tool: comfyui_list_models
# ---------------------------------------------------------------------------

class ListModelsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: Optional[str] = Field(default=None, description="Model folder/type to list files from (e.g. 'checkpoints', 'loras', 'vae', 'controlnet', 'upscale_models'). Omit to list the available folder types instead.")
    limit: int = Field(default=100, description="Max filenames to return when folder is set.", ge=1, le=1000)
    offset: int = Field(default=0, description="Offset into the file list when folder is set.", ge=0)


@mcp.tool(
    name="comfyui_list_models",
    annotations={
        "title": "List ComfyUI model files",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def comfyui_list_models(params: ListModelsInput, ctx: Context) -> str:
    """List available model folder types, or the files within one.

    Use this to discover valid checkpoint/LoRA/VAE/etc. filenames before
    building a graph -- ComfyUI will reject an unrecognized filename with a
    node validation error.

    Args:
        params (ListModelsInput): folder (e.g. 'checkpoints'), limit, offset.

    Returns:
        str: JSON object.

        With folder omitted: {"folders": [str, ...]} -- the available folder/type names.

        With folder set: {"folder": str, "total": int, "count": int, "offset": int,
        "has_more": bool, "files": [str, ...]}
        or {"error": str} if the folder name isn't recognized.

    Examples:
        - Use when: "what checkpoints are installed?" -> folder="checkpoints"
        - Use when: you don't know what folder names exist yet -> leave folder unset first
    """
    client = _client(ctx)

    if not params.folder:
        result = await _run(client.get_models(), "Failed to list model folders")
        if isinstance(result, dict) and "error" in result:
            return _json(result)
        return _json({"folders": result})

    result = await _run(client.get_models(folder=params.folder), "Failed to list models")
    if isinstance(result, dict) and "error" in result:
        return _json(result)

    files = result if isinstance(result, list) else []
    total = len(files)
    page = files[params.offset : params.offset + params.limit]
    return _json(
        {
            "folder": params.folder,
            "total": total,
            "count": len(page),
            "offset": params.offset,
            "has_more": params.offset + len(page) < total,
            "files": page,
        }
    )


# ---------------------------------------------------------------------------
# Tool: comfyui_list_embeddings
# ---------------------------------------------------------------------------

@mcp.tool(
    name="comfyui_list_embeddings",
    annotations={
        "title": "List available textual inversion embeddings",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def comfyui_list_embeddings(ctx: Context) -> str:
    """List the names of textual inversion embeddings installed in ComfyUI.

    Returns:
        str: JSON {"embeddings": [str, ...]}, or {"error": str} on failure.
    """
    client = _client(ctx)
    result = await _run(client.get_embeddings(), "Failed to list embeddings")
    if isinstance(result, dict) and "error" in result:
        return _json(result)
    return _json({"embeddings": result})


# ---------------------------------------------------------------------------
# Tool: comfyui_get_system_stats
# ---------------------------------------------------------------------------

@mcp.tool(
    name="comfyui_get_system_stats",
    annotations={
        "title": "Get ComfyUI system and device stats",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def comfyui_get_system_stats(ctx: Context) -> str:
    """Get ComfyUI's system info: Python/ComfyUI version, and per-device VRAM/RAM stats.

    Useful for diagnosing why a job might be slow, failing to load a large
    checkpoint, or to check free VRAM before queueing a big batch.

    Returns:
        str: JSON passthrough of ComfyUI's /system_stats response (python
        version, ComfyUI version, and a "devices" list with per-device
        name/type/vram_total/vram_free), or {"error": str} on failure.
    """
    client = _client(ctx)
    result = await _run(client.get_system_stats(), "Failed to get system stats")
    return _json(result)


# ---------------------------------------------------------------------------
# Tool: comfyui_save_output  (bridge ComfyUI output -> mounted folder)
# ---------------------------------------------------------------------------

class SaveOutputInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    prompt_id: Optional[str] = Field(
        default=None,
        description="Save every output image of this finished job. Resolves the job's images via history. Provide this OR an explicit filename.",
    )
    filename: Optional[str] = Field(
        default=None,
        description="Explicit image filename to save (as reported in a job's outputs). Alternative to prompt_id.",
    )
    subfolder: str = Field(default="", description="Subfolder of the explicit filename, if any.")
    type: ImageUploadType = Field(default=ImageUploadType.OUTPUT, description="Which ComfyUI directory the explicit file lives in.")
    dest_dir: Optional[str] = Field(
        default=None,
        description="Destination directory. Defaults to COMFYUI_MOUNT_DIR (the folder mounted into the assistant's sandbox).",
    )
    dest_filename: Optional[str] = Field(
        default=None,
        description="Rename the saved file. Only valid when saving a single image; ignored for a multi-image prompt_id save.",
    )
    overwrite: bool = Field(default=False, description="Overwrite an existing file at the destination instead of auto-suffixing.")


@mcp.tool(
    name="comfyui_save_output",
    annotations={
        "title": "Copy a ComfyUI render into the mounted folder",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
)
async def comfyui_save_output(params: SaveOutputInput, ctx: Context) -> str:
    """Copy a finished ComfyUI render out of ComfyUI into a folder the sandbox can reach.

    ComfyUI writes generated images into its own output/ directory, which the
    assistant's sandbox can't see. This fetches those bytes and writes them into
    COMFYUI_MOUNT_DIR (the mounted folder), where the assistant can then present
    them as file cards, post-process them, or caption them with real fonts.

    Provide either prompt_id (saves all of that job's output images) or an
    explicit filename/subfolder/type (saves that one image).

    Args:
        params (SaveOutputInput): prompt_id OR filename (+subfolder/type),
            dest_dir, dest_filename, overwrite.

    Returns:
        str: JSON {"saved_paths": [str, ...], "dest_dir": str}, or {"error": str}.

    Examples:
        - Use when: a generation finished and you want to show/edit the image ->
          comfyui_save_output(prompt_id="<id>").
        - Don't use when: you only need to eyeball the image once -- comfyui_view_image
          returns bytes inline without writing a file.
    """
    if not params.prompt_id and not params.filename:
        return _json({"error": "Provide either prompt_id or filename -- nothing to save otherwise."})

    client = _client(ctx)

    # Resolve the list of image refs to save.
    images: list[dict[str, str]]
    if params.prompt_id:
        result = await _run(client.get_history(prompt_id=params.prompt_id), "Failed to get history")
        if isinstance(result, dict) and "error" in result and "prompt_id" not in result:
            return _json(result)
        entry = result.get(params.prompt_id) if isinstance(result, dict) else None
        if not entry:
            return _json({"error": f"No finished job with prompt_id {params.prompt_id} in history (still running, or wrong id?)."})
        images = _extract_output_images(entry.get("outputs", {}))
        if not images:
            return _json({"error": f"Job {params.prompt_id} has no output images to save."})
    else:
        images = [{"filename": params.filename, "subfolder": params.subfolder, "type": params.type.value}]

    # Resolve + validate the destination directory.
    try:
        dest_root = Path(params.dest_dir) if params.dest_dir else config.mount_dir()
        dest_root = dest_root.expanduser().resolve()
        dest_root.mkdir(parents=True, exist_ok=True)
    except (OSError, config.ConfigError) as e:
        return _json({"error": f"Destination directory unusable: {e}"})

    if params.dest_filename and len(images) > 1:
        return _json({"error": "dest_filename can't be used when saving multiple images (a prompt_id with a batch). Save one at a time to rename."})

    saved: list[str] = []
    for img in images:
        try:
            data, _ = await client.view_image(
                filename=img["filename"], subfolder=img.get("subfolder", ""), image_type=img.get("type", "output")
            )
        except ComfyUIError as e:
            return _json({"error": f"Failed to fetch {img['filename']} from ComfyUI: {e}", "saved_paths": saved})

        out_name = params.dest_filename or img["filename"]
        try:
            target = config.resolve_within(dest_root, out_name)
        except config.ConfigError as e:
            return _json({"error": str(e), "saved_paths": saved})

        if not params.overwrite:
            target = _dedupe_path(target)
        try:
            target.write_bytes(data)
        except OSError as e:
            return _json({"error": f"Failed to write {target}: {e}", "saved_paths": saved})
        saved.append(str(target))

    return _json({"saved_paths": saved, "dest_dir": str(dest_root)})


def _dedupe_path(path: Path) -> Path:
    """Return `path`, or `path` with a numeric suffix if it already exists."""
    if not path.exists():
        return path
    stem, suffix, parent = path.stem, path.suffix, path.parent
    i = 1
    while True:
        candidate = parent / f"{stem}_{i}{suffix}"
        if not candidate.exists():
            return candidate
        i += 1


# ---------------------------------------------------------------------------
# Tool: comfyui_get_lora_metadata
# ---------------------------------------------------------------------------

class GetLoraMetadataInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    lora_name: str = Field(
        ...,
        description="LoRA filename as reported by comfyui_list_models(folder='loras'), e.g. 'dickbutt.safetensors' or 'style/foo.safetensors'.",
        min_length=1,
    )


@mcp.tool(
    name="comfyui_get_lora_metadata",
    annotations={
        "title": "Read a LoRA's trigger words / training metadata",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def comfyui_get_lora_metadata(params: GetLoraMetadataInput, ctx: Context) -> str:
    """Read a LoRA's embedded metadata (trigger words, base model, train resolution).

    Parses the safetensors header off disk -- cheap, no model load -- so you can
    stop guessing a LoRA's activation tokens or which base model it expects.
    Requires COMFYUI_LORA_DIR (or COMFYUI_MODELS_DIR) to be configured so the
    file can be located; ComfyUI's API exposes LoRA names but not their path.

    Args:
        params (GetLoraMetadataInput): lora_name.

    Returns:
        str: JSON {"lora_name": str, "trigger_words": [str, ...],
        "base_model": str|null, "train_resolution": str|null, "raw": {...}},
        or {"error": str} if the dir isn't configured or the file can't be read.

    Examples:
        - Use when: about to use a LoRA and you need its trigger word / sane
          strength -> comfyui_get_lora_metadata(lora_name="...").
    """
    directory = config.lora_dir()
    if directory is None:
        return _json({"error": "COMFYUI_LORA_DIR (or COMFYUI_MODELS_DIR) is not set, so LoRA files can't be located on disk. Set it in the server's environment/.env."})

    try:
        path = config.resolve_within(directory.expanduser().resolve(), params.lora_name)
    except config.ConfigError as e:
        return _json({"error": str(e)})

    try:
        metadata = read_safetensors_metadata(path)
    except SafetensorsError as e:
        return _json({"error": str(e)})

    summary = summarize_lora_metadata(metadata)
    summary["lora_name"] = params.lora_name
    return _json(summary)


# ---------------------------------------------------------------------------
# Tool: comfyui_list_templates
# ---------------------------------------------------------------------------

@mcp.tool(
    name="comfyui_list_templates",
    annotations={
        "title": "List available ComfyUI workflow templates",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def comfyui_list_templates(ctx: Context) -> str:
    """List server-side workflow templates and the slots each one accepts.

    Templates are canonical API graphs stored server-side; comfyui_run_template
    fills in only the slots. Use this to discover what's available and each
    template's slot names/defaults before calling comfyui_run_template.

    Returns:
        str: JSON {"templates": [{"name": str, "description": str,
        "slots": {slot: {default?, required?, description?}}}, ...]}.
    """
    return _json({"templates": list_templates()})


# ---------------------------------------------------------------------------
# Tool: comfyui_run_template
# ---------------------------------------------------------------------------

class RunTemplateInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., description="Template name from comfyui_list_templates (e.g. 'txt2img').", min_length=1)
    slots: dict[str, Any] = Field(default_factory=dict, description="Slot values to fill into the template. See comfyui_list_templates for each template's slots.")
    wait: bool = Field(default=True, description="Block until the job finishes and return its outputs.")
    timeout: int = Field(default=180, description="Max seconds to wait when wait=true.", ge=1, le=1800)

    @field_validator("slots", mode="before")
    @classmethod
    def _coerce_slots(cls, value: Any) -> Any:
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError as e:
                raise ValueError(f"slots was a string but not valid JSON: {e}") from e
        return value


@mcp.tool(
    name="comfyui_run_template",
    annotations={
        "title": "Run a named ComfyUI workflow template",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
)
async def comfyui_run_template(params: RunTemplateInput, ctx: Context) -> str:
    """Submit a stored workflow template, filling in only its slots.

    Avoids hand-retyping a large API graph (and the typos that come with it):
    the graph lives server-side and you pass just the parts that change. Discover
    templates and their slots with comfyui_list_templates.

    Args:
        params (RunTemplateInput): name, slots, wait, timeout.

    Returns:
        str: JSON. If wait=false: {"prompt_id": str, "number": float, "queued": true}.
        If wait=true: {"prompt_id": str, "status": str, "outputs": {...}}.
        On a bad template/slot: {"error": str}. Call comfyui_view_image or
        comfyui_save_output on the outputs to see the images.
    """
    try:
        graph = render_template(params.name, params.slots)
    except TemplateError as e:
        return _json({"error": str(e)})

    client = _client(ctx)
    try:
        submitted = await client.post_prompt(graph, client_id=_SERVER_CLIENT_ID)
    except ComfyUIError as e:
        return _json({"error": f"Failed to queue template '{params.name}': {e}"})

    prompt_id = submitted.get("prompt_id")
    if submitted.get("node_errors"):
        return _json({"error": "Graph validation failed", "node_errors": submitted["node_errors"], "prompt_id": prompt_id})

    if not params.wait:
        return _json({"prompt_id": prompt_id, "number": submitted.get("number"), "queued": True})

    try:
        entry = await client.wait_for_completion(prompt_id, timeout=params.timeout)
    except ComfyUITimeoutError as e:
        return _json({"error": str(e), "prompt_id": prompt_id})

    status = entry.get("status", {})
    return _json({"prompt_id": prompt_id, "status": status.get("status_str", "unknown"), "outputs": entry.get("outputs", {})})


# ---------------------------------------------------------------------------
# Tool: comfyui_get_progress
# ---------------------------------------------------------------------------

class GetProgressInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_id: str = Field(..., description="The prompt_id to report live progress for (from a wait=false submit).", min_length=1)


@mcp.tool(
    name="comfyui_get_progress",
    annotations={
        "title": "Get live progress / ETA for a running ComfyUI job",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def comfyui_get_progress(params: GetProgressInput, ctx: Context) -> str:
    """Report how far along a running job is (current node, step, percent).

    Fed by a background subscription to ComfyUI's websocket, so between a
    wait=false submit and completion you can report an ETA instead of just
    sleeping. Once a job leaves history/queue, or on an older ComfyUI that
    doesn't emit progress, this returns status "unknown".

    Args:
        params (GetProgressInput): prompt_id.

    Returns:
        str: JSON {"prompt_id": str, "status": str, "node": str|null,
        "step": int|null, "total": int|null, "percent": float|null,
        "ws_connected": bool}. status is unknown/pending/running/finished/error.
    """
    tracker = _progress(ctx)
    state = tracker.get(params.prompt_id)
    if state is None:
        return _json({
            "prompt_id": params.prompt_id,
            "status": "unknown",
            "node": None, "step": None, "total": None, "percent": None,
            "ws_connected": tracker.connected,
        })
    return _json({**state, "ws_connected": tracker.connected})


if __name__ == "__main__":
    mcp.run()
