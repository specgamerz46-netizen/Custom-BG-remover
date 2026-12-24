"""
Fine Hair & Edge Alpha Matting Engine.

Two modes:
1. Fast Mode (built-in, zero VRAM, instant):
   OpenCV narrow-band joint Guided Filter refinement over SAM 2.1 masks.
2. Studio AI Mode (MatAnyone 2):
   True memory-based video alpha matting for hair strands, fur, foliage & motion blur.
   Unloads SAM 2.1 first and runs with max_size=720 (auto-retry at 512 on OOM for 6 GB VRAM).
"""

from __future__ import annotations

import gc
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Callable, Dict, Any, Optional

import cv2
import numpy as np

from .compositor import guided_edge_refine
from .config import CHECKPOINTS_DIR, HARDWARE_DEFAULTS
from .sam2_engine import sam2_engine
from .video_io import get_ffmpeg_path


def is_matanyone2_installed() -> bool:
    try:
        import matanyone2  # type: ignore  # noqa: F401
        return True
    except Exception:
        return False


def _make_subclip_mp4(frames_dir: Path, start_f: int, end_f: int, fps: float, out_path: Path, reverse: bool = False) -> Path:
    """Create a temporary compact MP4 for MatAnyone 2's process_video API."""
    indices = list(range(end_f, start_f - 1, -1)) if reverse else list(range(start_f, end_f + 1))
    sample = cv2.imread(str(frames_dir / f"{indices[0]:05d}.jpg"))
    if sample is None:
        raise RuntimeError(f"Frame {indices[0]} missing.")
    h, w = sample.shape[:2]

    # Use FFmpeg if available for clean H.264, else OpenCV mp4v
    ffmpeg = get_ffmpeg_path()
    if ffmpeg:
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", f"{fps}",
            "-i", "-",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
            "-pix_fmt", "yuv420p",
            str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for idx in indices:
            img = cv2.imread(str(frames_dir / f"{idx:05d}.jpg"))
            if img is not None:
                proc.stdin.write(np.ascontiguousarray(img).tobytes())
        proc.stdin.close()
        proc.wait()
        if proc.returncode == 0 and out_path.exists():
            return out_path

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    for idx in indices:
        img = cv2.imread(str(frames_dir / f"{idx:05d}.jpg"))
        if img is not None:
            writer.write(img)
    writer.release()
    return out_path


def _extract_alpha_frames(alpha_video_path: Path, out_dir: Path, global_indices: list[int], target_size: tuple[int, int]) -> int:
    cap = cv2.VideoCapture(str(alpha_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to read alpha output video: {alpha_video_path}")
    tw, th = target_size
    count = 0
    for g_idx in global_indices:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if gray.shape[:2] != (th, tw):
            gray = cv2.resize(gray, (tw, th), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(out_dir / f"{g_idx:05d}.png"), gray)
        count += 1
    cap.release()
    return count


def run_fast_guided_refine(
    frames_dir: Path,
    masks_raw_dir: Path,
    masks_matte_dir: Path,
    num_frames: int,
    trim_start: int = 0,
    trim_end: Optional[int] = None,
    radius: int = 5,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Instant CPU/OpenCV edge-aware soft alpha refinement (zero VRAM required)."""
    masks_matte_dir.mkdir(parents=True, exist_ok=True)
    s_f = max(0, int(trim_start))
    e_f = min(num_frames - 1, int(trim_end if trim_end is not None else num_frames - 1))
    total = max(1, e_f - s_f + 1)
    done = 0

    for i, f_idx in enumerate(range(s_f, e_f + 1)):
        if cancel_event and cancel_event.is_set():
            raise RuntimeError("Edge refinement cancelled.")
        mp = masks_raw_dir / f"{f_idx:05d}.png"
        fp = frames_dir / f"{f_idx:05d}.jpg"
        if mp.exists() and fp.exists():
            frame = cv2.imread(str(fp))
            mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if frame is not None and mask is not None:
                refined = guided_edge_refine(frame, mask, radius=radius, eps=0.0025)
                cv2.imwrite(str(masks_matte_dir / f"{f_idx:05d}.png"), refined)
                done += 1
        if progress_cb and (i % 4 == 0 or i == total - 1):
            progress_cb((i + 1) / total, f"Refining edges {i + 1}/{total} (Fast Guided Filter)")

    if progress_cb:
        progress_cb(1.0, f"Fast edge refinement done ({done} frames).")
    return {"mode": "fast", "frames_refined": done}


def run_matanyone2_refine(
    frames_dir: Path,
    masks_raw_dir: Path,
    masks_matte_dir: Path,
    num_frames: int,
    fps: float,
    anchor_frame: int = 0,
    trim_start: int = 0,
    trim_end: Optional[int] = None,
    max_size: Optional[int] = None,
    warmup: Optional[int] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """
    Run MatAnyone 2 hair/fine-edge alpha matting across the tracked clip.
    Safely unloads SAM 2.1 first and automatically falls back from 720p -> 512p on OOM.
    """
    if not is_matanyone2_installed():
        raise RuntimeError(
            "MatAnyone 2 is not installed yet. Use 'Fast Edge Refine' now, or run Setup.bat to install MatAnyone 2."
        )

    import torch  # type: ignore
    from matanyone2 import MatAnyone2, InferenceCore  # type: ignore

    masks_matte_dir.mkdir(parents=True, exist_ok=True)
    s_f = max(0, int(trim_start))
    e_f = min(num_frames - 1, int(trim_end if trim_end is not None else num_frames - 1))
    anchor = max(s_f, min(e_f, int(anchor_frame)))

    anchor_mask_path = masks_raw_dir / f"{anchor:05d}.png"
    if not anchor_mask_path.exists():
        # Find nearest existing mask in range
        candidates = sorted(
            int(p.stem)
            for p in masks_raw_dir.glob("*.png")
            if s_f <= int(p.stem) <= e_f
        )
        if not candidates:
            raise ValueError("No SAM 2.1 masks found yet. Paint and Track your subject first.")
        anchor = min(candidates, key=lambda x: abs(x - anchor))
        anchor_mask_path = masks_raw_dir / f"{anchor:05d}.png"

    sample = cv2.imread(str(frames_dir / f"{anchor:05d}.jpg"))
    if sample is None:
        raise RuntimeError("Missing extracted frame.")
    orig_h, orig_w = sample.shape[:2]

    # Free ALL SAM 2.1 GPU memory before loading MatAnyone 2 (critical on RTX 3050 6 GB!)
    if progress_cb:
        progress_cb(0.03, "Freeing VRAM from SAM 2.1...")
    sam2_engine.unload_all()

    size_attempts = []
    req_size = int(max_size or HARDWARE_DEFAULTS["matanyone_max_size"])
    size_attempts.append(req_size)
    fb_size = HARDWARE_DEFAULTS["matanyone_fallback_size"]
    if fb_size < req_size:
        size_attempts.append(fb_size)

    n_warmup = int(warmup or HARDWARE_DEFAULTS["matanyone_warmup"])
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_cache = CHECKPOINTS_DIR / "matanyone2"
    model_cache.mkdir(parents=True, exist_ok=True)

    last_err: Optional[Exception] = None
    for attempt_size in size_attempts:
        tmp_dir = Path(tempfile.mkdtemp(prefix="custombg_ma2_"))
        model = None
        processor = None
        try:
            if progress_cb:
                progress_cb(0.08, f"Loading MatAnyone 2 (max {attempt_size}px for 6 GB VRAM)...")
            model = MatAnyone2.from_pretrained("PeiqingYang/MatAnyone2", cache_dir=str(model_cache))
            processor = InferenceCore(model, device=device)

            frames_refined = 0

            # Run forward pass: anchor -> e_f
            if progress_cb:
                progress_cb(0.18, f"Preparing forward matting clip ({anchor}–{e_f})...")
            fwd_video = _make_subclip_mp4(frames_dir, anchor, e_f, fps, tmp_dir / "fwd.mp4", reverse=False)
            fwd_out_dir = tmp_dir / "out_fwd"
            fwd_out_dir.mkdir(exist_ok=True)

            if cancel_event and cancel_event.is_set():
                raise RuntimeError("Matting cancelled.")

            if progress_cb:
                progress_cb(0.28, f"Running MatAnyone 2 forward pass ({e_f - anchor + 1} frames)...")
            _, fwd_alpha = processor.process_video(
                input_path=str(fwd_video),
                mask_path=str(anchor_mask_path),
                output_path=str(fwd_out_dir),
                n_warmup=n_warmup,
                max_size=attempt_size,
            )
            fwd_indices = list(range(anchor, e_f + 1))
            frames_refined += _extract_alpha_frames(Path(fwd_alpha), masks_matte_dir, fwd_indices, (orig_w, orig_h))

            # Run backward pass if anchor > s_f
            if anchor > s_f:
                if cancel_event and cancel_event.is_set():
                    raise RuntimeError("Matting cancelled.")
                if progress_cb:
                    progress_cb(0.65, f"Running MatAnyone 2 backward pass ({anchor - s_f + 1} frames)...")
                bwd_video = _make_subclip_mp4(frames_dir, s_f, anchor, fps, tmp_dir / "bwd.mp4", reverse=True)
                bwd_out_dir = tmp_dir / "out_bwd"
                bwd_out_dir.mkdir(exist_ok=True)
                _, bwd_alpha = processor.process_video(
                    input_path=str(bwd_video),
                    mask_path=str(anchor_mask_path),
                    output_path=str(bwd_out_dir),
                    n_warmup=n_warmup,
                    max_size=attempt_size,
                )
                bwd_indices = list(range(anchor, s_f - 1, -1))
                # Don't double count anchor
                _extract_alpha_frames(Path(bwd_alpha), masks_matte_dir, bwd_indices, (orig_w, orig_h))
                frames_refined = len(list(masks_matte_dir.glob("*.png")))

            if progress_cb:
                progress_cb(1.0, f"MatAnyone 2 hair matting done ({frames_refined} frames, {attempt_size}px).")
            return {"mode": "matanyone2", "frames_refined": frames_refined, "internal_size": attempt_size}

        except Exception as exc:
            last_err = exc
            is_oom = "out of memory" in str(exc).lower()
            if is_oom and attempt_size != size_attempts[-1]:
                if progress_cb:
                    progress_cb(0.1, f"VRAM limit hit at {attempt_size}px — retrying at {size_attempts[-1]}px...")
                continue
            raise
        finally:
            del processor
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            shutil.rmtree(tmp_dir, ignore_errors=True)

    if last_err:
        raise last_err
    return {"mode": "matanyone2", "frames_refined": 0}
