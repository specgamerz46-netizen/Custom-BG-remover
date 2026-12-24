"""FastAPI backend server for CustomBG Studio (local standalone desktop app)."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import psutil
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .compositor import composite_over_background, composite_to_bgra, refine_alpha
from .config import (
    EXPORTS_DIR,
    FRONTEND_DIST_DIR,
    HARDWARE_DEFAULTS,
    SAM2_MODELS,
    get_checkpoint_path,
)
from .matting_engine import is_matanyone2_installed, run_fast_guided_refine, run_matanyone2_refine
from .sam2_engine import download_checkpoint, is_sam2_installed, sam2_engine, sample_stroke_points
from .session import ProjectSession, list_recent_projects
from .video_io import export_video_stream, extract_frames_and_audio, get_ffmpeg_path


app = FastAPI(title="CustomBG Studio", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory active session cache + background job tracker
_sessions: Dict[str, ProjectSession] = {}
_jobs: Dict[str, Dict[str, Any]] = {}
_job_cancels: Dict[str, threading.Event] = {}

# Reference to PyWebView native window (injected by launcher.py when running standalone)
_native_window: Any = None


def set_native_window(win: Any) -> None:
    global _native_window
    _native_window = win


def _get_session(project_id: str) -> ProjectSession:
    if project_id not in _sessions:
        _sessions[project_id] = ProjectSession.load(project_id)
    return _sessions[project_id]


def _start_job(kind: str, worker_fn) -> str:
    job_id = uuid.uuid4().hex[:10]
    cancel_evt = threading.Event()
    _job_cancels[job_id] = cancel_evt
    _jobs[job_id] = {
        "job_id": job_id,
        "kind": kind,
        "status": "running",  # running | done | error | cancelled
        "progress": 0.0,
        "message": "Starting...",
        "result": None,
        "error": None,
        "started_at": time.time(),
        "updated_at": time.time(),
    }

    def update(pct: float, msg: str) -> None:
        j = _jobs.get(job_id)
        if j:
            j["progress"] = round(float(max(0.0, min(1.0, pct))), 4)
            j["message"] = msg
            j["updated_at"] = time.time()

    def runner() -> None:
        try:
            res = worker_fn(update, cancel_evt)
            j = _jobs[job_id]
            j["status"] = "done"
            j["progress"] = 1.0
            j["result"] = res
            j["message"] = j["message"] or "Completed"
            j["updated_at"] = time.time()
        except Exception as exc:
            j = _jobs[job_id]
            if cancel_evt.is_set() or "cancelled" in str(exc).lower():
                j["status"] = "cancelled"
                j["message"] = "Cancelled"
            else:
                j["status"] = "error"
                j["error"] = str(exc)
                j["message"] = f"Error: {exc}"
            j["updated_at"] = time.time()

    threading.Thread(target=runner, daemon=True).start()
    return job_id


def _native_dialog_open(title: str, filetypes: list[tuple[str, str]]) -> Optional[str]:
    # Prefer PyWebView native Windows dialog if running inside standalone window
    if _native_window is not None:
        try:
            import webview  # type: ignore

            ft = tuple(f"{label} ({pattern})" for label, pattern in filetypes)
            res = _native_window.create_file_dialog(webview.OPEN_DIALOG, allow_multiple=False, file_types=ft)
            if res and len(res) > 0:
                return str(res[0])
            return None
        except Exception:
            pass

    # Fallback: hidden Tk file dialog
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(title=title, filetypes=filetypes)
        root.destroy()
        return path or None
    except Exception:
        return None


def _native_dialog_save(title: str, default_name: str, filetypes: list[tuple[str, str]], default_ext: str) -> Optional[str]:
    if _native_window is not None:
        try:
            import webview  # type: ignore

            ft = tuple(f"{label} ({pattern})" for label, pattern in filetypes)
            res = _native_window.create_file_dialog(
                webview.SAVE_DIALOG,
                save_filename=default_name,
                directory=str(EXPORTS_DIR),
                file_types=ft,
            )
            if isinstance(res, (list, tuple)) and res:
                return str(res[0])
            if isinstance(res, str) and res:
                return res
            return None
        except Exception:
            pass

    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.asksaveasfilename(
            title=title,
            initialdir=str(EXPORTS_DIR),
            initialfile=default_name,
            defaultextension=default_ext,
            filetypes=filetypes,
        )
        root.destroy()
        return path or None
    except Exception:
        return None


def _native_dialog_folder(title: str) -> Optional[str]:
    if _native_window is not None:
        try:
            import webview  # type: ignore

            res = _native_window.create_file_dialog(webview.FOLDER_DIALOG, directory=str(EXPORTS_DIR))
            if res and len(res) > 0:
                return str(res[0])
            return None
        except Exception:
            pass

    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askdirectory(title=title, initialdir=str(EXPORTS_DIR))
        root.destroy()
        return path or None
    except Exception:
        return None


# ---------------- System & Models ----------------

@app.get("/api/system")
def get_system_status() -> Dict[str, Any]:
    gpu_name = "CPU Only"
    cuda_ok = False
    vram_total_mb = 0
    vram_used_mb = 0
    torch_version = None

    try:
        import torch  # type: ignore

        torch_version = torch.__version__
        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            vram_total_mb = int(total_b / (1024 * 1024))
            vram_used_mb = int((total_b - free_b) / (1024 * 1024))
    except Exception:
        pass

    vm = psutil.virtual_memory()
    models_status = []
    for key, info in SAM2_MODELS.items():
        ckpt = get_checkpoint_path(key)
        models_status.append(
            {
                **info,
                "downloaded": ckpt.exists() and ckpt.stat().st_size > 10_000_000,
                "path": str(ckpt),
            }
        )

    return {
        "gpu_name": gpu_name,
        "cuda_available": cuda_ok,
        "vram_total_mb": vram_total_mb,
        "vram_used_mb": vram_used_mb,
        "ram_total_gb": round(vm.total / (1024**3), 1),
        "ram_used_gb": round(vm.used / (1024**3), 1),
        "torch_version": torch_version,
        "sam2_installed": is_sam2_installed(),
        "matanyone2_installed": is_matanyone2_installed(),
        "ffmpeg_available": get_ffmpeg_path() is not None,
        "models": models_status,
        "defaults": HARDWARE_DEFAULTS,
        "exports_dir": str(EXPORTS_DIR),
    }


class DownloadModelRequest(BaseModel):
    model_key: str


@app.post("/api/models/download")
def api_download_model(req: DownloadModelRequest) -> Dict[str, str]:
    job_id = _start_job(
        "download_model",
        lambda cb, ce: {"path": str(download_checkpoint(req.model_key, progress_cb=cb, cancel_event=ce))},
    )
    return {"job_id": job_id}


# ---------------- Native Dialogs ----------------

@app.post("/api/dialog/open-video")
def dialog_open_video() -> Dict[str, Optional[str]]:
    path = _native_dialog_open(
        "Open Video Clip",
        [("Video files", "*.mp4 *.mov *.mkv *.avi *.webm *.m4v"), ("All files", "*.*")],
    )
    return {"path": path}


@app.post("/api/dialog/open-background")
def dialog_open_bg() -> Dict[str, Optional[str]]:
    path = _native_dialog_open(
        "Choose Background Image or Video",
        [
            ("Media files", "*.png *.jpg *.jpeg *.webp *.mp4 *.mov *.webm *.mkv"),
            ("Images", "*.png *.jpg *.jpeg *.webp"),
            ("Videos", "*.mp4 *.mov *.webm *.mkv"),
        ],
    )
    return {"path": path}


class SaveDialogRequest(BaseModel):
    format: str
    default_name: str


@app.post("/api/dialog/save-export")
def dialog_save_export(req: SaveDialogRequest) -> Dict[str, Optional[str]]:
    if req.format == "png_sequence":
        return {"path": _native_dialog_folder("Select Folder for PNG Sequence")}
    ext_map = {
        "prores_4444": (".mov", [("QuickTime ProRes 4444", "*.mov")]),
        "webm_vp9_alpha": (".webm", [("WebM VP9 Alpha", "*.webm")]),
    }
    ext, fts = ext_map.get(req.format, (".mp4", [("MP4 Video", "*.mp4")]))
    return {"path": _native_dialog_save("Save Exported Video", req.default_name, fts, ext)}


class RevealRequest(BaseModel):
    path: str


@app.post("/api/reveal-file")
def reveal_file(req: RevealRequest) -> Dict[str, bool]:
    p = Path(req.path)
    if p.exists():
        if p.is_dir():
            subprocess.Popen(["explorer", str(p)])
        else:
            subprocess.Popen(["explorer", f"/select,{p}"])
        return {"ok": True}
    return {"ok": False}


# ---------------- Projects ----------------

@app.get("/api/projects/recent")
def api_recent_projects() -> Dict[str, Any]:
    return {"projects": list_recent_projects()}


class OpenProjectRequest(BaseModel):
    video_path: str


@app.post("/api/projects/open")
def api_open_project(req: OpenProjectRequest) -> Dict[str, str]:
    vp = Path(req.video_path)
    if not vp.exists():
        raise HTTPException(status_code=404, detail=f"Video file not found: {vp}")

    def worker(cb, _ce):
        # Create project dir first with temporary placeholder metadata
        placeholder = {"name": vp.name, "path": str(vp), "num_frames": 1, "fps": 30.0, "width": 0, "height": 0, "duration": 0}
        sess = ProjectSession.create(placeholder)
        meta = extract_frames_and_audio(
            vp,
            sess.frames_dir,
            sess.audio_path,
            preview_dir=sess.preview_dir,
            preview_max_dim=HARDWARE_DEFAULTS["preview_max_dim"],
            jpeg_quality=HARDWARE_DEFAULTS["jpeg_quality"],
            progress_cb=cb,
        )
        sess.meta = meta
        sess.trim_start = 0
        sess.trim_end = max(0, meta["num_frames"] - 1)
        sess.save()
        _sessions[sess.project_id] = sess
        return sess.to_dict()

    job_id = _start_job("open_project", worker)
    return {"job_id": job_id}


@app.get("/api/projects/{project_id}")
def api_get_project(project_id: str) -> Dict[str, Any]:
    try:
        return _get_session(project_id).to_dict()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")


@app.delete("/api/projects/{project_id}")
def api_delete_project(project_id: str) -> Dict[str, bool]:
    sess = _sessions.pop(project_id, None)
    if sess is None:
        try:
            sess = ProjectSession.load(project_id)
        except FileNotFoundError:
            return {"ok": False}
    sess.delete()
    return {"ok": True}


@app.get("/api/projects/{project_id}/frame/{frame_idx}")
def api_get_frame(project_id: str, frame_idx: int, full: bool = Query(False)):
    sess = _get_session(project_id)
    fp = sess.frame_path(frame_idx, preview=not full)
    if not fp.exists():
        raise HTTPException(status_code=404, detail="Frame not found")
    return FileResponse(str(fp), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/projects/{project_id}/mask/{frame_idx}")
def api_get_mask(project_id: str, frame_idx: int, source: Optional[str] = Query(None)):
    sess = _get_session(project_id)
    mp = sess.mask_path(frame_idx, source=source)
    if not mp.exists():
        return Response(status_code=204)
    return FileResponse(str(mp), media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/projects/{project_id}/bg-media")
def api_get_bg_media(project_id: str):
    sess = _get_session(project_id)
    if not sess.bg_path or not Path(sess.bg_path).exists():
        raise HTTPException(status_code=404, detail="No background media set")
    p = Path(sess.bg_path)
    if sess.bg_type == "video":
        cap = cv2.VideoCapture(str(p))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise HTTPException(status_code=500, detail="Could not read background video frame")
        _, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return Response(content=buf.tobytes(), media_type="image/jpeg")
    return FileResponse(str(p))


class SetBgRequest(BaseModel):
    path: Optional[str] = None


@app.post("/api/projects/{project_id}/set-bg")
def api_set_bg(project_id: str, req: SetBgRequest) -> Dict[str, Any]:
    sess = _get_session(project_id)
    if not req.path:
        sess.bg_path = None
        sess.bg_type = None
    else:
        p = Path(req.path)
        if not p.exists():
            raise HTTPException(status_code=404, detail="Background file not found")
        ext = p.suffix.lower()
        sess.bg_path = str(p)
        sess.bg_type = "video" if ext in (".mp4", ".mov", ".mkv", ".webm", ".avi") else "image"
    sess.save()
    return sess.to_dict()


class UpdateSettingsRequest(BaseModel):
    settings: Optional[Dict[str, Any]] = None
    mask_source: Optional[str] = None
    sam_model: Optional[str] = None
    trim_start: Optional[int] = None
    trim_end: Optional[int] = None


@app.patch("/api/projects/{project_id}/settings")
def api_update_settings(project_id: str, req: UpdateSettingsRequest) -> Dict[str, Any]:
    sess = _get_session(project_id)
    if req.settings:
        sess.settings.update(req.settings)
    if req.mask_source in ("raw", "matte"):
        sess.mask_source = req.mask_source
    if req.sam_model in SAM2_MODELS:
        sess.sam_model = req.sam_model
    if req.trim_start is not None:
        sess.trim_start = max(0, min(int(req.trim_start), sess.meta["num_frames"] - 1))
    if req.trim_end is not None:
        sess.trim_end = max(sess.trim_start, min(int(req.trim_end), sess.meta["num_frames"] - 1))
    sess.save()
    return sess.to_dict()


# ---------------- Interactive Brush & Keyframe Editing ----------------

class StrokePoint(BaseModel):
    x: float
    y: float


class SmartBrushRequest(BaseModel):
    frame_idx: int
    stroke: List[StrokePoint]
    label: int = 1  # 1 = Smart Brush (add), 0 = Smart Eraser (subtract)
    model_key: Optional[str] = None


@app.post("/api/projects/{project_id}/smart-brush")
def api_smart_brush(project_id: str, req: SmartBrushRequest) -> Dict[str, Any]:
    sess = _get_session(project_id)
    f_idx = int(req.frame_idx)
    if f_idx < 0 or f_idx >= sess.meta.get("num_frames", 0):
        raise HTTPException(status_code=400, detail="Frame index out of range")

    model_key = req.model_key or sess.sam_model or HARDWARE_DEFAULTS["default_sam_model"]
    if req.model_key and req.model_key in SAM2_MODELS:
        sess.sam_model = req.model_key

    # Sample sparse smart prompt points from the painted stroke
    sampled = sample_stroke_points([p.model_dump() for p in req.stroke], label=req.label)
    if not sampled:
        raise HTTPException(status_code=400, detail="Empty brush stroke")

    frame_bgr = sess.read_frame(f_idx, preview=False)
    sess.push_undo(f_idx)

    kf = sess.keyframes.setdefault(str(f_idx), {"points": [], "manual": False})
    existing_pts: List[Dict[str, Any]] = kf.get("points", [])
    # Keep prompt history bounded so inference stays snappy & crisp
    new_pts = (existing_pts + sampled)[-48:]
    kf["points"] = new_pts
    kf["manual"] = False

    try:
        mask_u8 = sam2_engine.predict_frame_mask(
            project_id=project_id,
            frame_idx=f_idx,
            frame_bgr=frame_bgr,
            points=new_pts,
            model_key=model_key,
            use_prev_logits=len(existing_pts) > 0,
        )
    except Exception as exc:
        # Roll back undo snapshot on failure so UI state stays clean
        sess.undo()
        raise HTTPException(status_code=500, detail=str(exc))

    sess.write_mask(f_idx, mask_u8, source="raw")
    # If user edits a keyframe, switch view back to raw so they see live edit immediately
    sess.mask_source = "raw"
    sess.save()
    return {
        "session": sess.to_dict(),
        "frame_idx": f_idx,
        "points_added": len(sampled),
    }


class ManualMaskRequest(BaseModel):
    frame_idx: int
    mask_png_base64: str  # Full-res or canvas-res grayscale/RGBA PNG encoded from client canvas


@app.post("/api/projects/{project_id}/manual-mask")
def api_manual_mask(project_id: str, req: ManualMaskRequest) -> Dict[str, Any]:
    sess = _get_session(project_id)
    f_idx = int(req.frame_idx)
    raw_b64 = req.mask_png_base64.split(",", 1)[-1]
    data = base64.b64decode(raw_b64)
    arr = np.frombuffer(data, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise HTTPException(status_code=400, detail="Invalid mask PNG payload")

    if decoded.ndim == 3:
        mask_u8 = decoded[:, :, 3] if decoded.shape[2] == 4 else cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY)
    else:
        mask_u8 = decoded

    w = int(sess.meta["width"])
    h = int(sess.meta["height"])
    if mask_u8.shape[:2] != (h, w):
        mask_u8 = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)

    mask_u8 = ((mask_u8 > 127).astype(np.uint8)) * 255
    sess.push_undo(f_idx)
    sess.write_mask(f_idx, mask_u8, source="raw")
    kf = sess.keyframes.setdefault(str(f_idx), {"points": [], "manual": True})
    kf["manual"] = True
    sess.mask_source = "raw"
    sess.save()
    return {"session": sess.to_dict(), "frame_idx": f_idx}


class FrameActionRequest(BaseModel):
    frame_idx: int


@app.post("/api/projects/{project_id}/clear-frame")
def api_clear_frame(project_id: str, req: FrameActionRequest) -> Dict[str, Any]:
    sess = _get_session(project_id)
    sess.clear_frame(req.frame_idx)
    return {"session": sess.to_dict(), "frame_idx": req.frame_idx}


@app.post("/api/projects/{project_id}/reset-all")
def api_reset_all(project_id: str) -> Dict[str, Any]:
    sess = _get_session(project_id)
    sess.reset_all_masks()
    return {"session": sess.to_dict()}


@app.post("/api/projects/{project_id}/undo")
def api_undo(project_id: str) -> Dict[str, Any]:
    sess = _get_session(project_id)
    f_idx = sess.undo()
    return {"session": sess.to_dict(), "frame_idx": f_idx}


@app.post("/api/projects/{project_id}/redo")
def api_redo(project_id: str) -> Dict[str, Any]:
    sess = _get_session(project_id)
    f_idx = sess.redo()
    return {"session": sess.to_dict(), "frame_idx": f_idx}


# ---------------- Heavy GPU Jobs (Track, Matting, Export) ----------------

class TrackRequest(BaseModel):
    model_key: Optional[str] = None


@app.post("/api/projects/{project_id}/track")
def api_track_video(project_id: str, req: TrackRequest) -> Dict[str, str]:
    sess = _get_session(project_id)
    model_key = req.model_key or sess.sam_model or HARDWARE_DEFAULTS["default_sam_model"]
    if model_key in SAM2_MODELS:
        sess.sam_model = model_key
        sess.save()

    def worker(cb, ce):
        res = sam2_engine.propagate_video(
            frames_dir=sess.frames_dir,
            masks_out_dir=sess.masks_raw_dir,
            num_frames=int(sess.meta["num_frames"]),
            keyframes=sess.keyframes,
            model_key=model_key,
            trim_start=sess.trim_start,
            trim_end=sess.trim_end,
            progress_cb=cb,
            cancel_event=ce,
        )
        sess.mask_source = "raw"
        sess.save()
        return {"track": res, "session": sess.to_dict()}

    return {"job_id": _start_job("track", worker)}


class RefineMatteRequest(BaseModel):
    mode: str = "matanyone2"  # "matanyone2" | "fast"
    max_size: Optional[int] = None
    anchor_frame: Optional[int] = None


@app.post("/api/projects/{project_id}/refine-matte")
def api_refine_matte(project_id: str, req: RefineMatteRequest) -> Dict[str, str]:
    sess = _get_session(project_id)

    def worker(cb, ce):
        if req.mode == "fast":
            res = run_fast_guided_refine(
                frames_dir=sess.frames_dir,
                masks_raw_dir=sess.masks_raw_dir,
                masks_matte_dir=sess.masks_matte_dir,
                num_frames=int(sess.meta["num_frames"]),
                trim_start=sess.trim_start,
                trim_end=sess.trim_end,
                radius=5,
                progress_cb=cb,
                cancel_event=ce,
            )
        else:
            kf_indices = sorted(int(k) for k in sess.keyframes.keys())
            anchor = req.anchor_frame if req.anchor_frame is not None else (kf_indices[0] if kf_indices else sess.trim_start)
            res = run_matanyone2_refine(
                frames_dir=sess.frames_dir,
                masks_raw_dir=sess.masks_raw_dir,
                masks_matte_dir=sess.masks_matte_dir,
                num_frames=int(sess.meta["num_frames"]),
                fps=float(sess.meta["fps"]),
                anchor_frame=anchor,
                trim_start=sess.trim_start,
                trim_end=sess.trim_end,
                max_size=req.max_size,
                progress_cb=cb,
                cancel_event=ce,
            )
        sess.has_matte = True
        sess.mask_source = "matte"
        sess.save()
        return {"matte": res, "session": sess.to_dict()}

    return {"job_id": _start_job("refine_matte", worker)}


class ExportRequest(BaseModel):
    output_path: str
    format: str = "prores_4444"  # prores_4444 | webm_vp9_alpha | green_screen | blue_screen | solid_color | composite | alpha_matte | png_sequence
    quality: str = "high"        # draft | balanced | high
    bg_color: Optional[str] = None
    trim_start: Optional[int] = None
    trim_end: Optional[int] = None


@app.post("/api/projects/{project_id}/export")
def api_export(project_id: str, req: ExportRequest) -> Dict[str, str]:
    sess = _get_session(project_id)

    def worker(cb, ce):
        w = int(sess.meta["width"])
        h = int(sess.meta["height"])
        fps = float(sess.meta["fps"])
        num_frames = int(sess.meta["num_frames"])
        t_start = req.trim_start if req.trim_start is not None else sess.trim_start
        t_end = req.trim_end if req.trim_end is not None else sess.trim_end

        # Prepare optional background image or video reader
        bg_img: Optional[np.ndarray] = None
        bg_cap: Optional[cv2.VideoCapture] = None
        if req.format == "composite" and sess.bg_path and Path(sess.bg_path).exists():
            if sess.bg_type == "video":
                bg_cap = cv2.VideoCapture(sess.bg_path)
            else:
                bg_img = cv2.imread(sess.bg_path)

        # Tiny 3-frame mask cache for temporal smoothing with minimal RAM
        mask_cache: Dict[int, Optional[np.ndarray]] = {}

        def get_raw_mask(idx: int) -> Optional[np.ndarray]:
            if idx < 0 or idx >= num_frames:
                return None
            if idx not in mask_cache:
                mask_cache[idx] = sess.read_mask(idx)
                if len(mask_cache) > 5:
                    oldest = sorted(mask_cache.keys())[0]
                    mask_cache.pop(oldest, None)
            return mask_cache[idx]

        def render_frame(idx: int) -> np.ndarray:
            frame_bgr = sess.read_frame(idx, preview=False)
            raw = get_raw_mask(idx)
            if raw is None:
                raw = np.zeros((h, w), dtype=np.uint8)
            elif raw.shape[:2] != (h, w):
                raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR)

            neighbors = None
            if float(sess.settings.get("temporal_smooth", 0.0) or 0.0) > 0.001:
                neighbors = (get_raw_mask(idx - 1), get_raw_mask(idx + 1))

            alpha = refine_alpha(raw, frame_bgr, sess.settings, neighbor_masks=neighbors)

            if req.format in ("prores_4444", "webm_vp9_alpha", "png_sequence"):
                return composite_to_bgra(frame_bgr, alpha, sess.settings)
            if req.format == "alpha_matte":
                return cv2.cvtColor(alpha, cv2.COLOR_GRAY2BGR)
            if req.format == "green_screen":
                return composite_over_background(frame_bgr, alpha, sess.settings, bg_color_hex="#00b140")
            if req.format == "blue_screen":
                return composite_over_background(frame_bgr, alpha, sess.settings, bg_color_hex="#0047bb")
            if req.format == "solid_color":
                return composite_over_background(
                    frame_bgr, alpha, sess.settings, bg_color_hex=req.bg_color or sess.settings.get("bg_color", "#00b140")
                )
            # Composite over custom image or looping video background
            bg_cur = bg_img
            if bg_cap is not None:
                ok, bf = bg_cap.read()
                if not ok:
                    bg_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, bf = bg_cap.read()
                bg_cur = bf if ok else None
            return composite_over_background(
                frame_bgr,
                alpha,
                sess.settings,
                bg_bgr=bg_cur,
                bg_color_hex=req.bg_color or sess.settings.get("bg_color", "#00b140"),
            )

        try:
            return export_video_stream(
                output_path=Path(req.output_path),
                export_format=req.format,
                fps=fps,
                width=w,
                height=h,
                num_frames=num_frames,
                render_frame_fn=render_frame,
                audio_path=sess.audio_path if sess.meta.get("has_audio") else None,
                trim_start=t_start,
                trim_end=t_end,
                quality=req.quality,
                progress_cb=cb,
                cancel_event=ce,
            )
        finally:
            if bg_cap is not None:
                bg_cap.release()

    return {"job_id": _start_job("export", worker)}


# ---------------- Jobs & SSE ----------------

@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str) -> Dict[str, Any]:
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str) -> Dict[str, bool]:
    evt = _job_cancels.get(job_id)
    if evt:
        evt.set()
        return {"ok": True}
    return {"ok": False}


@app.get("/api/jobs/{job_id}/events")
async def api_job_events(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    async def gen():
        while True:
            job = _jobs.get(job_id)
            if not job:
                break
            yield f"data: {json.dumps(job)}\n\n"
            if job["status"] in ("done", "error", "cancelled"):
                break
            await asyncio.sleep(0.18)

    return StreamingResponse(gen(), media_type="text/event-stream")


# ---------------- Static Built Frontend (Standalone Mode) ----------------

if FRONTEND_DIST_DIR.exists():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/")
    def serve_index():
        return FileResponse(str(FRONTEND_DIST_DIR / "index.html"))

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = FRONTEND_DIST_DIR / full_path
        if candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST_DIR / "index.html"))
