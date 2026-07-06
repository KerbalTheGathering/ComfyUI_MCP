"""Builds ComfyUI API-format prompt graphs for the high-level convenience tools.

ComfyUI's native input is a node graph (the same JSON you get from the web UI's
"Save (API Format)" export) -- not a simple params dict. comfyui_generate_image
hides that by assembling the standard checkpoint -> CLIP encode x2 -> empty
latent -> KSampler -> VAE decode -> save image graph that ships with ComfyUI's
own script_examples/basic_api_example.py, parametrized from plain arguments.

Advanced/custom graphs should go through comfyui_queue_prompt directly with a
graph exported from the ComfyUI UI.
"""

from __future__ import annotations

import random
from typing import Any, Optional

MAX_SEED = 2**63 - 1


def random_seed() -> int:
    return random.randint(0, MAX_SEED)


def build_txt2img_graph(
    checkpoint: str,
    positive_prompt: str,
    negative_prompt: str = "",
    width: int = 512,
    height: int = 512,
    steps: int = 20,
    cfg: float = 8.0,
    sampler_name: str = "euler",
    scheduler: str = "normal",
    seed: Optional[int] = None,
    batch_size: int = 1,
    denoise: float = 1.0,
    filename_prefix: str = "ComfyUI",
) -> dict[str, Any]:
    """Build a standard text-to-image API-format graph.

    Node ids mirror ComfyUI's own basic_api_example.py so the graph looks
    familiar if a user pastes it into the ComfyUI web UI to inspect it.
    """
    resolved_seed = random_seed() if seed is None else seed

    return {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": resolved_seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "denoise": denoise,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": checkpoint},
        },
        "5": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": width, "height": height, "batch_size": batch_size},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": positive_prompt, "clip": ["4", 1]},
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative_prompt, "clip": ["4", 1]},
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": filename_prefix, "images": ["8", 0]},
        },
    }
