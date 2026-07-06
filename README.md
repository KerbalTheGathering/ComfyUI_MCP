# comfyui-mcp

MCP server exposing a local (or LAN) ComfyUI instance's HTTP API as tools, so an
LLM client (Claude Desktop, Claude Code, etc.) can queue generations, inspect the
queue/history, upload reference images, browse installed models/nodes, and pull
back generated images -- without hand-rolling `curl` calls every time.

Built with Python + FastMCP, stdio transport (local subprocess, talks to ComfyUI
over HTTP on `127.0.0.1:8188` by default).

## Requirements

- Python 3.10+
- A running ComfyUI instance reachable over HTTP (default assumes the same
  machine, default port)

## Install

```bash
cd comfyui-mcp   # this directory
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

## Configure

Environment variables (optional -- sane defaults for a local install):

| Variable | Default | Purpose |
|---|---|---|
| `COMFYUI_BASE_URL` | `http://127.0.0.1:8188` | Where ComfyUI's API is reachable |
| `COMFYUI_HTTP_TIMEOUT` | `30` | Per-request HTTP timeout in seconds (not the job-wait timeout, which is a per-tool-call parameter) |

Copy `.env.example` to `.env` and edit if your ComfyUI runs on a different
host/port, or just set the variables in your MCP client config (see below).

## Register with an MCP client

**Claude Code:**
```bash
claude mcp add comfyui -- python /absolute/path/to/comfyui-mcp/comfyui_mcp/server.py
```

**Claude Desktop** (`claude_desktop_config.json`):
```json
{
  "mcpServers": {
    "comfyui": {
      "command": "python",
      "args": ["/absolute/path/to/comfyui-mcp/comfyui_mcp/server.py"],
      "env": {
        "COMFYUI_BASE_URL": "http://127.0.0.1:8188"
      }
    }
  }
}
```

Use the venv's Python interpreter path (`.venv/Scripts/python.exe` on Windows,
`.venv/bin/python` on macOS/Linux) if you don't want to rely on a global install.

## Tools

| Tool | Purpose |
|---|---|
| `comfyui_generate_image` | High-level text-to-image: builds a standard txt2img graph and submits it (checkpoint, prompts, size, sampler, steps, cfg, seed, etc.) |
| `comfyui_queue_prompt` | Submit any raw API-format node graph (img2img, ControlNet, LoRA, custom nodes -- anything exported from ComfyUI's "Save (API Format)") |
| `comfyui_get_queue` | List running/pending jobs |
| `comfyui_manage_queue` | Clear pending queue, or remove specific pending jobs |
| `comfyui_get_history` | Get a finished job's result, or list recent history |
| `comfyui_manage_history` | Clear history, or remove specific entries |
| `comfyui_interrupt` | Stop the currently running job |
| `comfyui_free_memory` | Unload models / free VRAM |
| `comfyui_upload_image` | Upload a reference image (for img2img, ControlNet, etc.) |
| `comfyui_upload_mask` | Upload an inpainting mask tied to a reference image |
| `comfyui_view_image` | Fetch actual image bytes for a filename (the only tool that returns image content) |
| `comfyui_get_node_info` | Browse/inspect node types and their input/output schemas |
| `comfyui_list_models` | List model folder types, or filenames within one (checkpoints, loras, vae, ...) |
| `comfyui_list_embeddings` | List installed textual-inversion embeddings |
| `comfyui_get_system_stats` | Python/ComfyUI version + per-device VRAM/RAM |

## Design notes

- **Endpoint shapes were verified against ComfyUI's actual `server.py`**
  (fetched from `comfyanonymous/ComfyUI` master), not assumed, since the API
  has no formal versioned spec.
- **Images are references, not inline bytes, by default.** `comfyui_generate_image`
  and `comfyui_get_history` return `{filename, subfolder, type}` for each output
  image; call `comfyui_view_image` to actually fetch and view one. This keeps
  responses small when a batch produces several images, most of which the agent
  won't need to inspect.
- **Large ComfyUI payloads are summarized by default.** `/object_info` (all node
  schemas) and `/queue`/`/history` (which embed full node graphs) can be tens to
  hundreds of KB. `comfyui_get_queue`, `comfyui_get_history`, and
  `comfyui_get_node_info` default to condensed output with a `summary=false` /
  explicit `node_class` escape hatch for full detail.
- **`wait` + polling instead of the `/ws` WebSocket.** ComfyUI's real-time
  progress feed is a websocket, which doesn't map cleanly onto a synchronous
  tool call. `comfyui_generate_image` / `comfyui_queue_prompt` instead poll
  `/history/{prompt_id}` (the endpoint only populates once a job finishes) up to
  a per-call `timeout`. If a job runs long, `wait=false` returns immediately
  with a `prompt_id` to check later via `comfyui_get_history`.
- **No response_format (json/markdown) toggle.** Every tool returns plain JSON.
  For a single-user local tool this is simpler and more predictable than
  maintaining two output shapes per tool; revisit if this ever needs to serve a
  chat-facing UI that benefits from markdown.
- **Newer `/api/jobs` endpoint intentionally not used.** ComfyUI's current
  master branch has a richer job-status API (`/api/jobs/{id}` with explicit
  pending/in_progress/completed/failed status), but it's very recent and may
  not exist on older ComfyUI installs. `/history` + `/queue` are long-standing
  and work everywhere, so they're used for polling instead. Worth revisiting if
  you're always running latest ComfyUI.

## Testing

No live ComfyUI instance was reachable from the environment this was built in.
It was verified with: syntax/import checks, all 15 tools registering cleanly
with FastMCP, Pydantic model validation (required fields, defaults, `extra`
rejection), unit tests of the pure `build_txt2img_graph` graph builder, and a
full mocked-HTTP integration pass (`httpx.MockTransport` standing in for
ComfyUI) exercising every tool's success and error paths -- including the
`comfyui_generate_image` submit-and-poll flow, node-validation-error surfacing,
image upload/mask multipart encoding, and `comfyui_view_image`'s binary
`Image` return.

**Exercise it against your real ComfyUI instance** before relying on it for
anything important -- especially `comfyui_generate_image`, since checkpoint/
sampler/scheduler names are install-specific (use `comfyui_list_models` and
`comfyui_get_node_info(node_class="KSampler")` to find valid values for your
setup).
