# ComfyUI MCP — Improvement Brief

Additions to the ComfyUI MCP that would materially improve how well the assistant can fulfill image-generation requests, given the platform constraints. Ranked by leverage. Every item below is grounded in friction hit during a real dickbutt/Krea2 session (memes, LoRA blends, cinematic optical-realism renders, QHD).

## Constraints (fixed — only the MCP code can change)

- The **MCP server process runs on the Windows host.** It can see ComfyUI's `output/` folder **and** the Windows folders, including the one mounted into the assistant's Linux sandbox (`E:\Claude\Projects\Krea2`).
- The **assistant runs in a separate Linux sandbox.** No shared filesystem or localhost with the Windows machine. It can only exchange files through the mounted folder.
- ComfyUI itself and the sandbox mounts cannot be changed.

## The key architectural insight

The MCP is the **only possible bridge** between ComfyUI's output and the assistant's reach. The single biggest limitation this session — being unable to move rendered pixels out of ComfyUI — exists purely because no tool crosses that gap. The MCP, sitting on Windows with access to both the ComfyUI output dir and the mounted folder, is perfectly positioned to close it. Most other limitations follow from this one.

---

## Tier 1 — Unlocks things currently impossible

### 1a. Save/mirror outputs into the mounted folder
```
comfyui_save_output(
    prompt_id: str | None,
    filename: str | None,
    subfolder: str = "",
    dest_dir: str = <default: the mounted Krea2 folder>,
) -> { "saved_path": str }
```
Copy a finished render from ComfyUI's `output/` into the mounted folder (or auto-mirror: on job completion, mirror new outputs to e.g. `E:\Claude\Projects\Krea2\comfy_out\`).

**Why it's the top priority:** the moment images land in the mounted folder, the assistant can:
- return them as clickable file cards (`present_files`) instead of "go dig in your output folder,"
- post-process them in the sandbox (crop, montage, contact sheets, re-caption),
- **caption them with real fonts** instead of the single monospace font ComfyUI's `DrawText+` exposes.

This one tool fixes file delivery, sandbox editing, and typography — all indirectly.

### 1b. (Optional) Server-side caption/overlay
```
comfyui_caption(image_ref, top: str = "", bottom: str = "",
                style: dict = {...font, size, stroke, color...}) -> { "saved_path": str }
```
Because the MCP is on Windows, it has Impact and every system font. A PIL-based overlay done there gives proper meme typography and writes straight to the mount. **Note:** if 1a exists, the assistant can do this itself in-sandbox — so 1b is convenience, not a must.

---

## Tier 2 — Kills the two biggest sources of error/waste

### 2a. LoRA metadata reader
```
comfyui_get_lora_metadata(lora_name: str) -> {
    "trigger_words": [...],
    "base_model": str,
    "train_resolution": str,
    "raw": {...ss_*, modelspec.* fields...}
}
```
Parse the safetensors `__metadata__` header (cheap: read the 8-byte little-endian length prefix, then that many bytes of JSON — no model load required). Surface trigger words, base model, training resolution, and `ss_*` / `modelspec` fields.

**Why:** trigger words and sane strengths were pure guesswork this session — the dickbutt LoRA's trigger was guessed, and its strength ceiling (fries at 100, wants ~0.9) was found by burning a render. G-Man's intended look was only known because the user described it. For a LoRA-stacking practice, this ends the guesswork.

### 2b. Named workflow templates
```
comfyui_run_template(name: str, slots: dict) -> { "prompt_id": str }
# e.g. slots = { prompt, seed, resolution, lora_strengths, caption_top, caption_bottom }
```
Store canonical workflows server-side (ship the Krea2 base graph + the optical-realism/film-grain tail + the caption stack as templates). The assistant passes only the slots.

**Why:** a 25-node graph was hand-retyped dozens of times, and once shipped a `dependency_cycle` typo in the DrawText chain. Templates remove ~90% of authored JSON and nearly all of the typo risk.

---

## Tier 3 — Speed & observability on long renders

### 3a. Typed `params` schema on `queue_prompt`
`params` is currently untyped (`{}`), which caused batched submits in one message to serialize to strings and fail validation. Give it the real `QueuePromptInput` shape (and/or accept a JSON string and `json.loads` it defensively). Enables safe parallel submits.

### 3b. Progress / ETA
```
comfyui_get_progress(prompt_id: str) -> { "node": str, "step": int, "total": int, "percent": float }
```
Surface ComfyUI's websocket progress (subscribe once, cache latest per prompt_id). Between submit and completion the assistant is blind and just sleeps/polls; a percent lets it report an ETA.

### 3c. Thumbnail param on `view_image`
```
comfyui_view_image(..., max_dim: int | None = None)
```
Return a downscaled preview. ~30 images were QA'd this session, every one full-res; a 768px option would cut the review-loop cost dramatically with no other change.

### 3d. Non-blocking-friendly waits
`wait=true` times out at the transport layer on QHD even with `timeout=300`, forcing a submit-then-poll fallback. Either decouple/raise that ceiling or add `comfyui_get_result(prompt_id, block=true)` that long-polls in chunks.

---

## Tier 4 — Nice-to-have

- **`comfyui_queue_batch([...])` + `comfyui_get_results([ids])`** — enqueue N and fetch many at once, for scene sets.
- **Pre-flight estimate** — predicted VRAM + time for a graph. QHD with the 2× VAE reaches ~5120×2880 and flirts with the 24 GB ceiling; a heads-up avoids OOM/slow before committing.

---

## If you only do one / two

1. **Tier 1a (save-to-mount).** Turns file delivery, real-font captions, montages, and sandbox editing from impossible into trivial.
2. **Tier 2a (LoRA metadata reader).** Ends the trigger-word and strength guesswork that a LoRA-stacking workflow lives and dies on.

## Implementation notes

- **safetensors header:** first 8 bytes = uint64 LE header length `N`; next `N` bytes = UTF-8 JSON; the `__metadata__` key holds the string dict. Read only `8 + N` bytes.
- **ComfyUI progress:** available over the `/ws` websocket (`type: "progress"` messages carry `value`/`max`, and `executing` carries the current node). Cache the latest per `client_id`/`prompt_id`.
- **Windows fonts for captions:** `C:\Windows\Fonts\impact.ttf` etc.; PIL `ImageFont.truetype` + `ImageDraw.text(..., stroke_width, stroke_fill)` for outlined meme text.
- **Mount path:** the assistant's mounted folder corresponds to `E:\Claude\Projects\Krea2` on Windows — default `dest_dir` there so saved files are immediately visible to the assistant.
