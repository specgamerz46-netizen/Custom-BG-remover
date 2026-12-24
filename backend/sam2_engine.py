"""
Meta SAM 2.1 Engine tuned for RTX 3050 6 GB VRAM + 12 GB System RAM.

- Instant interactive Smart Brush / Smart Eraser using SAM2ImagePredictor
  with cached image embeddings (~50ms per stroke on RTX 3050).
- Chunked bidirectional multi-keyframe video tracking using SAM2VideoPredictor
  with SSD hardlink windows + CPU offloading so RAM & VRAM stay low.
"""

from __future__ import annotations

import gc
import os
import shutil
import tempfile
import threading
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Any, List, Optional, Tuple

import cv2
import numpy as np

from .config import CHECKPOINTS_DIR, HARDWARE_DEFAULTS, SAM2_MODELS, get_checkpoint_path


def _torch_info() -> Tuple[bool, Optional[str]]:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return True, "cuda"
        return False, "cpu"
    except Exception:
        return False, None


def is_sam2_installed() -> bool:
    try:
        import sam2  # type: ignore  # noqa: F401
        return True
    except Exception:
        return False


def download_checkpoint(
    model_key: str,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Path:
    info = SAM2_MODELS.get(model_key)
    if not info:
        raise ValueError(f"Unknown SAM 2.1 model '{model_key}'. Choose from: {list(SAM2_MODELS.keys())}")
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    dest = get_checkpoint_path(model_key)
    if dest.exists() and dest.stat().st_size > 10_000_000:
        if progress_cb:
            progress_cb(1.0, f"{info['label']} already downloaded.")
        return dest

    tmp = dest.with_suffix(".part")
    url = info["url"]
    if progress_cb:
        progress_cb(0.02, f"Downloading {info['label']} (~{info['size_mb']} MB)...")

    req = urllib.request.Request(url, headers={"User-Agent": "CustomBGStudio/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length", info["size_mb"] * 1024 * 1024))
        downloaded = 0
        chunk = 1024 * 512
        with open(tmp, "wb") as f:
            while True:
                if cancel_event and cancel_event.is_set():
                    f.close()
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError("Download cancelled.")
                buf = resp.read(chunk)
                if not buf:
                    break
                f.write(buf)
                downloaded += len(buf)
                if progress_cb and total > 0:
                    pct = min(0.99, downloaded / total)
                    mb = downloaded / (1024 * 1024)
                    tmb = total / (1024 * 1024)
                    progress_cb(pct, f"Downloading {info['label']}: {mb:.1f} / {tmb:.1f} MB")

    tmp.replace(dest)
    if progress_cb:
        progress_cb(1.0, f"{info['label']} ready.")
    return dest


def sample_stroke_points(
    stroke: List[Dict[str, float]],
    label: int,
    min_dist: float = 18.0,
    max_points: int = 12,
) -> List[Dict[str, Any]]:
    """Convert a freehand brush polyline into clean, evenly spaced SAM prompt points."""
    if not stroke:
        return []
    kept: List[Dict[str, Any]] = []
    for pt in stroke:
        x, y = float(pt["x"]), float(pt["y"])
        if not kept:
            kept.append({"x": int(round(x)), "y": int(round(y)), "label": int(label)})
            continue
        dx = x - kept[-1]["x"]
        dy = y - kept[-1]["y"]
        if (dx * dx + dy * dy) >= (min_dist * min_dist):
            kept.append({"x": int(round(x)), "y": int(round(y)), "label": int(label)})

    # Always include stroke endpoint if distinct
    last = stroke[-1]
    lx, ly = int(round(float(last["x"]))), int(round(float(last["y"])))
    if kept and (abs(lx - kept[-1]["x"]) > 6 or abs(ly - kept[-1]["y"]) > 6):
        kept.append({"x": lx, "y": ly, "label": int(label)})

    # Thin evenly if stroke was very long
    if len(kept) > max_points:
        idxs = np.linspace(0, len(kept) - 1, max_points, dtype=int)
        kept = [kept[i] for i in idxs]
    return kept


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


class SAM2Engine:
    """Thread-safe wrapper managing SAM 2.1 image & video predictors cleanly on 6 GB VRAM."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._model_key: Optional[str] = None
        self._image_predictor: Any = None
        self._video_predictor: Any = None
        # Cached embedding key = (project_id, frame_idx, model_key)
        self._cached_embed_key: Optional[Tuple[str, int, str]] = None
        self._cached_logits: Optional[np.ndarray] = None

    def _get_device_and_dtype(self):
        import torch  # type: ignore

        if torch.cuda.is_available():
            # Ampere (RTX 3050) supports native fast BF16 Tensor Cores
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            return torch.device("cuda"), dtype
        return torch.device("cpu"), torch.float32

    def unload_all(self) -> None:
        with self._lock:
            self._image_predictor = None
            self._video_predictor = None
            self._cached_embed_key = None
            self._cached_logits = None
            self._model_key = None
            gc.collect()
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass

    def _unload_video(self) -> None:
        self._video_predictor = None
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _unload_image(self) -> None:
        self._image_predictor = None
        self._cached_embed_key = None
        self._cached_logits = None
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _ensure_checkpoint(self, model_key: str, progress_cb=None, cancel_event=None) -> Path:
        ckpt = get_checkpoint_path(model_key)
        if not ckpt.exists() or ckpt.stat().st_size < 10_000_000:
            download_checkpoint(model_key, progress_cb=progress_cb, cancel_event=cancel_event)
        return ckpt

    def _ensure_image_predictor(self, model_key: str):
        if not is_sam2_installed():
            raise RuntimeError(
                "SAM 2.1 is not installed yet. Run Setup.bat to install PyTorch CUDA and SAM 2.1."
            )
        if self._image_predictor is not None and self._model_key == model_key:
            return self._image_predictor

        self._unload_video()
        self._unload_image()

        ckpt = self._ensure_checkpoint(model_key)
        cfg = SAM2_MODELS[model_key]["config"]
        device, _ = self._get_device_and_dtype()

        from sam2.build_sam import build_sam2  # type: ignore
        from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore

        sam_model = build_sam2(cfg, str(ckpt), device=device)
        self._image_predictor = SAM2ImagePredictor(sam_model)
        self._model_key = model_key
        self._cached_embed_key = None
        self._cached_logits = None
        return self._image_predictor

    def _ensure_video_predictor(self, model_key: str, progress_cb=None, cancel_event=None):
        if not is_sam2_installed():
            raise RuntimeError(
                "SAM 2.1 is not installed yet. Run Setup.bat to install PyTorch CUDA and SAM 2.1."
            )
        if self._video_predictor is not None and self._model_key == model_key:
            return self._video_predictor

        self._unload_image()
        self._unload_video()

        ckpt = self._ensure_checkpoint(model_key, progress_cb=progress_cb, cancel_event=cancel_event)
        cfg = SAM2_MODELS[model_key]["config"]
        device, _ = self._get_device_and_dtype()

        from sam2.build_sam import build_sam2_video_predictor  # type: ignore

        self._video_predictor = build_sam2_video_predictor(cfg, str(ckpt), device=device)
        self._model_key = model_key
        return self._video_predictor

    def predict_frame_mask(
        self,
        project_id: str,
        frame_idx: int,
        frame_bgr: np.ndarray,
        points: List[Dict[str, Any]],
        model_key: str = "small",
        box: Optional[List[float]] = None,
        use_prev_logits: bool = True,
    ) -> np.ndarray:
        """
        Run instant SAM 2.1 edge-snapping prediction for a single frame.
        Returns full-res uint8 mask (0 or 255). Works identically on frame 0, middle, or last frame.
        """
        import torch  # type: ignore

        if not points and not box:
            return np.zeros(frame_bgr.shape[:2], dtype=np.uint8)

        with self._lock:
            predictor = self._ensure_image_predictor(model_key)
            _, dtype = self._get_device_and_dtype()
            embed_key = (project_id, int(frame_idx), model_key)

            with torch.inference_mode(), torch.autocast(
                device_type="cuda" if torch.cuda.is_available() else "cpu",
                dtype=dtype,
                enabled=torch.cuda.is_available(),
            ):
                if self._cached_embed_key != embed_key:
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    predictor.set_image(frame_rgb)
                    self._cached_embed_key = embed_key
                    self._cached_logits = None

                pts_arr = np.array([[p["x"], p["y"]] for p in points], dtype=np.float32) if points else None
                lbl_arr = np.array([int(p["label"]) for p in points], dtype=np.int32) if points else None
                box_arr = np.array(box, dtype=np.float32) if box else None
                mask_in = self._cached_logits if (use_prev_logits and self._cached_logits is not None and len(points) > 1) else None

                masks, scores, logits = predictor.predict(
                    point_coords=pts_arr,
                    point_labels=lbl_arr,
                    box=box_arr,
                    mask_input=mask_in,
                    multimask_output=True,
                )
                best_idx = int(np.argmax(scores))
                best_mask = masks[best_idx]
                self._cached_logits = logits[best_idx : best_idx + 1]

        out = (best_mask > 0.5).astype(np.uint8) * 255
        if out.shape[:2] != frame_bgr.shape[:2]:
            out = cv2.resize(out, (frame_bgr.shape[1], frame_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        return out

    def propagate_video(
        self,
        frames_dir: Path,
        masks_out_dir: Path,
        num_frames: int,
        keyframes: Dict[str, Dict[str, Any]],
        model_key: str = "small",
        trim_start: int = 0,
        trim_end: Optional[int] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """
        Bidirectional multi-keyframe SAM 2.1 propagation with SSD chunking.
        Stays comfortably within 6 GB VRAM & 12 GB RAM even for 20s 60fps HD clips.
        """
        import torch  # type: ignore

        anchor_indices = sorted(
            int(k)
            for k in keyframes.keys()
            if (masks_out_dir / f"{int(k):05d}.png").exists() or keyframes[k].get("points")
        )
        if not anchor_indices:
            raise ValueError("Paint at least one Smart Brush or Manual Brush stroke before tracking.")

        start_f = max(0, int(trim_start))
        end_f = min(num_frames - 1, int(trim_end if trim_end is not None else num_frames - 1))
        total_span = max(1, end_f - start_f + 1)

        # Pick chunk size conservatively for 6 GB VRAM / 12 GB RAM
        chunk_size = HARDWARE_DEFAULTS["sam_chunk_size"]
        if model_key == "base_plus":
            chunk_size = 100
        elif model_key == "tiny":
            chunk_size = 200
        overlap = HARDWARE_DEFAULTS["sam_chunk_overlap"]

        with self._lock:
            if progress_cb:
                progress_cb(0.02, f"Loading {SAM2_MODELS[model_key]['label']} for tracking...")
            predictor = self._ensure_video_predictor(model_key, progress_cb=progress_cb, cancel_event=cancel_event)
            _, dtype = self._get_device_and_dtype()

            # Read target frame size once
            sample = cv2.imread(str(frames_dir / f"{start_f:05d}.jpg"))
            if sample is None:
                raise RuntimeError("Missing extracted video frames on disk.")
            orig_h, orig_w = sample.shape[:2]

            # Build chunks covering [start_f, end_f] starting around the first anchor frame
            # Primary forward pass from first anchor inside range (or nearest anchor)
            in_range_anchors = [i for i in anchor_indices if start_f <= i <= end_f]
            first_anchor = in_range_anchors[0] if in_range_anchors else anchor_indices[0]

            # Build forward segments [seg_start .. seg_end] and backward segments
            segments: List[Tuple[int, int, bool]] = []  # (seg_start, seg_end, reverse)

            # Forward segments from first_anchor -> end_f
            cur = max(start_f, first_anchor)
            while cur <= end_f:
                s_end = min(end_f, cur + chunk_size - 1)
                segments.append((cur, s_end, False))
                if s_end >= end_f:
                    break
                cur = max(cur + 1, s_end - overlap + 1)

            # Backward segments from first_anchor -> start_f (if user painted after start_f)
            if first_anchor > start_f:
                cur_end = first_anchor
                while cur_end >= start_f:
                    s_start = max(start_f, cur_end - chunk_size + 1)
                    segments.append((s_start, cur_end, True))
                    if s_start <= start_f:
                        break
                    cur_end = min(cur_end - 1, s_start + overlap - 1)

            processed_frames = set()

            try:
                for seg_idx, (seg_start, seg_end, reverse) in enumerate(segments):
                    if cancel_event and cancel_event.is_set():
                        raise RuntimeError("Tracking cancelled by user.")

                    seg_len = seg_end - seg_start + 1
                    tmp_dir = Path(tempfile.mkdtemp(prefix="custombg_sam2_"))
                    try:
                        # Create zero-copy hardlinks for just this chunk window
                        for local_i, global_i in enumerate(range(seg_start, seg_end + 1)):
                            src = frames_dir / f"{global_i:05d}.jpg"
                            if src.exists():
                                _link_or_copy(src, tmp_dir / f"{local_i:05d}.jpg")

                        direction_label = "backward" if reverse else "forward"
                        if progress_cb:
                            progress_cb(
                                min(0.95, len(processed_frames) / total_span),
                                f"Tracking {direction_label} (frames {seg_start}–{seg_end})...",
                            )

                        with torch.inference_mode(), torch.autocast(
                            device_type="cuda" if torch.cuda.is_available() else "cpu",
                            dtype=dtype,
                            enabled=torch.cuda.is_available(),
                        ):
                            state = predictor.init_state(
                                video_path=str(tmp_dir),
                                offload_video_to_cpu=True,
                                offload_state_to_cpu=True,
                                async_loading_frames=False,
                            )

                            # Register all user keyframes inside this window (exact mask beats raw points for manual fixes!)
                            seg_anchors = [a for a in anchor_indices if seg_start <= a <= seg_end]
                            # Also seed from handoff boundary frame produced by previous chunk
                            seed_global = seg_end if reverse else seg_start
                            if not seg_anchors or seed_global not in seg_anchors:
                                handoff_mask = masks_out_dir / f"{seed_global:05d}.png"
                                if handoff_mask.exists() and seed_global not in seg_anchors:
                                    seg_anchors.insert(0, seed_global)

                            if not seg_anchors:
                                # Nothing to seed in this segment
                                predictor.reset_state(state)
                                continue

                            for g_idx in seg_anchors:
                                local_idx = g_idx - seg_start
                                m_path = masks_out_dir / f"{g_idx:05d}.png"
                                kf = keyframes.get(str(g_idx))
                                if m_path.exists():
                                    m_u8 = cv2.imread(str(m_path), cv2.IMREAD_GRAYSCALE)
                                    if m_u8 is not None and np.any(m_u8 > 127):
                                        if m_u8.shape[:2] != (orig_h, orig_w):
                                            m_u8 = cv2.resize(m_u8, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                                        mask_bool = (m_u8 > 127)
                                        predictor.add_new_mask(
                                            inference_state=state,
                                            frame_idx=local_idx,
                                            obj_id=1,
                                            mask=mask_bool,
                                        )
                                        continue
                                # Fallback to stored point prompts
                                if kf and kf.get("points"):
                                    pts = np.array([[p["x"], p["y"]] for p in kf["points"]], dtype=np.float32)
                                    lbls = np.array([int(p["label"]) for p in kf["points"]], dtype=np.int32)
                                    predictor.add_new_points_or_box(
                                        inference_state=state,
                                        frame_idx=local_idx,
                                        obj_id=1,
                                        points=pts,
                                        labels=lbls,
                                    )

                            # Start from the boundary closest to propagation origin
                            start_local = (seg_len - 1) if reverse else 0
                            if seg_anchors:
                                # If segment contains the primary anchor, start right from it
                                if first_anchor in seg_anchors:
                                    start_local = first_anchor - seg_start

                            for out_local_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
                                state,
                                start_frame_idx=start_local,
                                reverse=reverse,
                            ):
                                if cancel_event and cancel_event.is_set():
                                    raise RuntimeError("Tracking cancelled by user.")

                                g_idx = seg_start + int(out_local_idx)
                                # Never overwrite a user's explicitly edited keyframe mask!
                                if str(g_idx) in keyframes and (masks_out_dir / f"{g_idx:05d}.png").exists():
                                    processed_frames.add(g_idx)
                                else:
                                    mask_np = (out_mask_logits[0] > 0.0).cpu().numpy().squeeze()
                                    if mask_np.ndim == 2:
                                        mask_u8 = (mask_np.astype(np.uint8)) * 255
                                        if mask_u8.shape[:2] != (orig_h, orig_w):
                                            mask_u8 = cv2.resize(mask_u8, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                                        cv2.imwrite(str(masks_out_dir / f"{g_idx:05d}.png"), mask_u8)
                                        processed_frames.add(g_idx)

                                if progress_cb:
                                    pct = min(0.99, len(processed_frames) / total_span)
                                    progress_cb(
                                        pct,
                                        f"Tracking {direction_label}: frame {g_idx} ({len(processed_frames)}/{total_span})",
                                    )

                            predictor.reset_state(state)
                    finally:
                        shutil.rmtree(tmp_dir, ignore_errors=True)
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
            finally:
                # Always free VRAM after tracking finishes so GPU stays cool & ready
                self._unload_video()

        if progress_cb:
            progress_cb(1.0, f"Tracked {len(processed_frames)} frames successfully.")

        return {
            "frames_tracked": len(processed_frames),
            "total_span": total_span,
            "model": model_key,
            "anchors": anchor_indices,
        }


sam2_engine = SAM2Engine()
