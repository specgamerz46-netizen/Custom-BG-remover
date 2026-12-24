"""Non-destructive project session & fast NVMe SSD mask cache manager."""

from __future__ import annotations

import json
import shutil
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .compositor import DEFAULT_SETTINGS
from .config import HARDWARE_DEFAULTS, PROJECTS_DIR


class ProjectSession:
    def __init__(self, project_id: str, project_dir: Optional[Path] = None):
        self.project_id = project_id
        self.dir = project_dir or (PROJECTS_DIR / project_id)
        self.frames_dir = self.dir / "frames"
        self.preview_dir = self.dir / "preview"
        self.masks_raw_dir = self.dir / "masks_raw"
        self.masks_matte_dir = self.dir / "masks_matte"
        self.audio_path = self.dir / "audio.m4a"
        self.session_file = self.dir / "session.json"

        for d in (self.frames_dir, self.preview_dir, self.masks_raw_dir, self.masks_matte_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.meta: Dict[str, Any] = {}
        self.settings: Dict[str, Any] = dict(DEFAULT_SETTINGS)
        # keyframes: str(frame_idx) -> { "points": [{"x": int, "y": int, "label": 0|1}], "manual": bool }
        self.keyframes: Dict[str, Dict[str, Any]] = {}
        self.mask_source: str = "raw"  # "raw" (SAM 2.1) or "matte" (MatAnyone 2)
        self.has_matte: bool = False
        self.sam_model: str = HARDWARE_DEFAULTS["default_sam_model"]
        self.bg_path: Optional[str] = None
        self.bg_type: Optional[str] = None  # "image" | "video"
        self.trim_start: int = 0
        self.trim_end: int = 0
        self.updated_at: float = time.time()

        # Bounded PNG-byte Undo/Redo stacks per session (super lightweight in RAM)
        max_u = HARDWARE_DEFAULTS["max_undo_steps"]
        self._undo_stack: deque[Tuple[int, Optional[bytes], Optional[Dict[str, Any]]]] = deque(maxlen=max_u)
        self._redo_stack: deque[Tuple[int, Optional[bytes], Optional[Dict[str, Any]]]] = deque(maxlen=max_u)

    @classmethod
    def create(cls, meta: Dict[str, Any]) -> "ProjectSession":
        pid = uuid.uuid4().hex[:10]
        s = cls(pid)
        s.meta = meta
        s.trim_start = 0
        s.trim_end = max(0, int(meta.get("num_frames", 1)) - 1)
        s.save()
        return s

    @classmethod
    def load(cls, project_id: str) -> "ProjectSession":
        pdir = PROJECTS_DIR / project_id
        sfile = pdir / "session.json"
        if not sfile.exists():
            raise FileNotFoundError(f"Project '{project_id}' not found.")
        data = json.loads(sfile.read_text(encoding="utf-8"))
        s = cls(project_id, pdir)
        s.meta = data.get("meta", {})
        s.settings = {**DEFAULT_SETTINGS, **data.get("settings", {})}
        s.keyframes = data.get("keyframes", {})
        s.mask_source = data.get("mask_source", "raw")
        s.has_matte = bool(data.get("has_matte", False))
        s.sam_model = data.get("sam_model", HARDWARE_DEFAULTS["default_sam_model"])
        s.bg_path = data.get("bg_path")
        s.bg_type = data.get("bg_type")
        s.trim_start = int(data.get("trim_start", 0))
        s.trim_end = int(data.get("trim_end", max(0, int(s.meta.get("num_frames", 1)) - 1)))
        s.updated_at = float(data.get("updated_at", time.time()))
        return s

    def save(self) -> None:
        self.updated_at = time.time()
        payload = {
            "project_id": self.project_id,
            "meta": self.meta,
            "settings": self.settings,
            "keyframes": self.keyframes,
            "mask_source": self.mask_source,
            "has_matte": self.has_matte,
            "sam_model": self.sam_model,
            "bg_path": self.bg_path,
            "bg_type": self.bg_type,
            "trim_start": self.trim_start,
            "trim_end": self.trim_end,
            "updated_at": self.updated_at,
        }
        tmp = self.session_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.session_file)

    def to_dict(self) -> Dict[str, Any]:
        masked_frames = len(list(self.masks_raw_dir.glob("*.png")))
        matted_frames = len(list(self.masks_matte_dir.glob("*.png")))
        return {
            "project_id": self.project_id,
            "meta": self.meta,
            "settings": self.settings,
            "keyframes": self.keyframes,
            "keyframe_indices": sorted(int(k) for k in self.keyframes.keys()),
            "mask_source": self.mask_source,
            "has_matte": self.has_matte or matted_frames > 0,
            "masked_frames_count": masked_frames,
            "matted_frames_count": matted_frames,
            "sam_model": self.sam_model,
            "bg_path": self.bg_path,
            "bg_type": self.bg_type,
            "trim_start": self.trim_start,
            "trim_end": self.trim_end,
            "can_undo": len(self._undo_stack) > 0,
            "can_redo": len(self._redo_stack) > 0,
            "updated_at": self.updated_at,
        }

    def frame_path(self, frame_idx: int, preview: bool = False) -> Path:
        name = f"{int(frame_idx):05d}.jpg"
        if preview and self.meta.get("has_preview_frames"):
            p = self.preview_dir / name
            if p.exists():
                return p
        return self.frames_dir / name

    def mask_path(self, frame_idx: int, source: Optional[str] = None) -> Path:
        src = source or self.mask_source
        folder = self.masks_matte_dir if (src == "matte" and self.has_matte) else self.masks_raw_dir
        p = folder / f"{int(frame_idx):05d}.png"
        if src == "matte" and not p.exists():
            # Gracefully fall back to raw mask if matte hasn't been generated for this frame
            return self.masks_raw_dir / f"{int(frame_idx):05d}.png"
        return p

    def read_frame(self, frame_idx: int, preview: bool = False) -> np.ndarray:
        fp = self.frame_path(frame_idx, preview=preview)
        img = cv2.imread(str(fp))
        if img is None:
            raise FileNotFoundError(f"Frame {frame_idx} not found at {fp}")
        return img

    def read_mask(self, frame_idx: int, source: Optional[str] = None) -> Optional[np.ndarray]:
        mp = self.mask_path(frame_idx, source=source)
        if not mp.exists():
            return None
        return cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)

    def write_mask(self, frame_idx: int, mask_u8: np.ndarray, source: str = "raw") -> None:
        folder = self.masks_matte_dir if source == "matte" else self.masks_raw_dir
        folder.mkdir(parents=True, exist_ok=True)
        out = folder / f"{int(frame_idx):05d}.png"
        cv2.imwrite(str(out), mask_u8)

    def push_undo(self, frame_idx: int) -> None:
        mp = self.masks_raw_dir / f"{int(frame_idx):05d}.png"
        raw_bytes = mp.read_bytes() if mp.exists() else None
        kf = self.keyframes.get(str(frame_idx))
        kf_copy = json.loads(json.dumps(kf)) if kf is not None else None
        self._undo_stack.append((int(frame_idx), raw_bytes, kf_copy))
        self._redo_stack.clear()

    def _apply_snapshot(self, frame_idx: int, raw_bytes: Optional[bytes], kf_data: Optional[Dict[str, Any]]) -> None:
        mp = self.masks_raw_dir / f"{int(frame_idx):05d}.png"
        if raw_bytes is None:
            mp.unlink(missing_ok=True)
        else:
            mp.write_bytes(raw_bytes)
        if kf_data is None:
            self.keyframes.pop(str(frame_idx), None)
        else:
            self.keyframes[str(frame_idx)] = kf_data
        self.save()

    def undo(self) -> Optional[int]:
        if not self._undo_stack:
            return None
        frame_idx, prev_bytes, prev_kf = self._undo_stack.pop()
        # Capture current into redo
        mp = self.masks_raw_dir / f"{int(frame_idx):05d}.png"
        cur_bytes = mp.read_bytes() if mp.exists() else None
        cur_kf = self.keyframes.get(str(frame_idx))
        cur_kf_copy = json.loads(json.dumps(cur_kf)) if cur_kf is not None else None
        self._redo_stack.append((frame_idx, cur_bytes, cur_kf_copy))
        self._apply_snapshot(frame_idx, prev_bytes, prev_kf)
        return frame_idx

    def redo(self) -> Optional[int]:
        if not self._redo_stack:
            return None
        frame_idx, next_bytes, next_kf = self._redo_stack.pop()
        mp = self.masks_raw_dir / f"{int(frame_idx):05d}.png"
        cur_bytes = mp.read_bytes() if mp.exists() else None
        cur_kf = self.keyframes.get(str(frame_idx))
        cur_kf_copy = json.loads(json.dumps(cur_kf)) if cur_kf is not None else None
        self._undo_stack.append((frame_idx, cur_bytes, cur_kf_copy))
        self._apply_snapshot(frame_idx, next_bytes, next_kf)
        return frame_idx

    def clear_frame(self, frame_idx: int) -> None:
        self.push_undo(frame_idx)
        (self.masks_raw_dir / f"{int(frame_idx):05d}.png").unlink(missing_ok=True)
        (self.masks_matte_dir / f"{int(frame_idx):05d}.png").unlink(missing_ok=True)
        self.keyframes.pop(str(frame_idx), None)
        self.save()

    def reset_all_masks(self) -> None:
        for folder in (self.masks_raw_dir, self.masks_matte_dir):
            for f in folder.glob("*.png"):
                f.unlink(missing_ok=True)
        self.keyframes.clear()
        self.has_matte = False
        self.mask_source = "raw"
        self._undo_stack.clear()
        self._redo_stack.clear()
        self.save()

    def delete(self) -> None:
        if self.dir.exists():
            shutil.rmtree(self.dir, ignore_errors=True)


def list_recent_projects(limit: int = 12) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not PROJECTS_DIR.exists():
        return items
    for pdir in PROJECTS_DIR.iterdir():
        sfile = pdir / "session.json"
        if not sfile.exists():
            continue
        try:
            data = json.loads(sfile.read_text(encoding="utf-8"))
            meta = data.get("meta", {})
            items.append(
                {
                    "project_id": data.get("project_id", pdir.name),
                    "name": meta.get("name", pdir.name),
                    "width": meta.get("width", 0),
                    "height": meta.get("height", 0),
                    "duration": meta.get("duration", 0),
                    "num_frames": meta.get("num_frames", 0),
                    "keyframes_count": len(data.get("keyframes", {})),
                    "updated_at": data.get("updated_at", 0),
                }
            )
        except Exception:
            continue
    items.sort(key=lambda x: x["updated_at"], reverse=True)
    return items[:limit]
