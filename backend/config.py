"""Configuration & hardware-tuned defaults for CustomBG Studio."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "workspace_data"
PROJECTS_DIR = DATA_DIR / "projects"
CHECKPOINTS_DIR = DATA_DIR / "checkpoints"
EXPORTS_DIR = DATA_DIR / "exports"
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"

for _d in (DATA_DIR, PROJECTS_DIR, CHECKPOINTS_DIR, EXPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Official Meta SAM 2.1 checkpoints (lightweight -> balanced -> high detail)
SAM2_MODELS: Dict[str, Dict[str, Any]] = {
    "tiny": {
        "id": "tiny",
        "label": "SAM 2.1 Tiny (Fastest)",
        "description": "Ultra-fast, lowest VRAM (~3 GB peak). Great for simple objects.",
        "filename": "sam2.1_hiera_tiny.pt",
        "config": "configs/sam2.1/sam2.1_hiera_t.yaml",
        "url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
        "size_mb": 156,
        "recommended_vram_gb": 4,
    },
    "small": {
        "id": "small",
        "label": "SAM 2.1 Small (Recommended)",
        "description": "Best speed/quality balance for RTX 3050 6 GB (~4 GB peak).",
        "filename": "sam2.1_hiera_small.pt",
        "config": "configs/sam2.1/sam2.1_hiera_s.yaml",
        "url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
        "size_mb": 184,
        "recommended_vram_gb": 6,
    },
    "base_plus": {
        "id": "base_plus",
        "label": "SAM 2.1 Base+ (Highest Detail)",
        "description": "Sharper complex edges; slower on 6 GB VRAM. Uses chunked windowing.",
        "filename": "sam2.1_hiera_base_plus.pt",
        "config": "configs/sam2.1/sam2.1_hiera_b+.yaml",
        "url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt",
        "size_mb": 324,
        "recommended_vram_gb": 6,
    },
}

# Tuned specifically for Ryzen 7 + 12 GB RAM + RTX 3050 6 GB VRAM + 5-20s HD clips
HARDWARE_DEFAULTS: Dict[str, Any] = {
    "default_sam_model": "small",
    "sam_chunk_size": 150,          # Max frames per SAM 2.1 video state (keeps RAM < 4 GB)
    "sam_chunk_overlap": 6,         # Overlap frames between chunks for seamless handoff
    "preview_max_dim": 1280,        # Interactive preview resolution (full res used on export)
    "jpeg_quality": 92,             # SSD frame cache JPEG quality
    "matanyone_max_size": 720,      # Default short-side cap for MatAnyone 2 on 6 GB VRAM
    "matanyone_fallback_size": 512, # Automatic OOM retry size
    "matanyone_warmup": 10,         # First-frame warmup iterations
    "max_undo_steps": 25,           # Bounded PNG-byte undo snapshots per session
    "server_host": "127.0.0.1",
    "server_port": int(os.environ.get("CUSTOMBG_PORT", "17865")),
}


def get_checkpoint_path(model_key: str) -> Path:
    info = SAM2_MODELS.get(model_key) or SAM2_MODELS[HARDWARE_DEFAULTS["default_sam_model"]]
    return CHECKPOINTS_DIR / info["filename"]
