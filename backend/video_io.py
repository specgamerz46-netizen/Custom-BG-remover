"""FFmpeg / FFprobe video I/O pipeline with full alpha & audio support."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import zipfile
from pathlib import Path
from typing import Callable, Dict, Any, Optional, Tuple

import cv2
import numpy as np


_WIN_FFMPEG_CANDIDATES = [
    r"C:\ffmpeg\bin",
    r"C:\Program Files\ffmpeg\bin",
    r"C:\ProgramData\chocolatey\bin",
]


def _find_binary(name: str) -> Optional[str]:
    found = shutil.which(name)
    if found:
        return found

    # Check common Windows install locations including WinGet Links / Packages
    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates = list(_WIN_FFMPEG_CANDIDATES)
    if local_app:
        candidates.append(str(Path(local_app) / "Microsoft" / "WinGet" / "Links"))
        pkgs = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if pkgs.exists():
            for match in pkgs.glob(f"*FFmpeg*/**/bin/{name}.exe"):
                return str(match)

    for folder in candidates:
        exe = Path(folder) / f"{name}.exe"
        if exe.exists():
            return str(exe)

    # imageio-ffmpeg fallback (ships ffmpeg only, no ffprobe)
    if name == "ffmpeg":
        try:
            import imageio_ffmpeg  # type: ignore

            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass
    return None


def get_ffmpeg_path() -> Optional[str]:
    return _find_binary("ffmpeg")


def get_ffprobe_path() -> Optional[str]:
    return _find_binary("ffprobe")


def _parse_fps(rate_str: str) -> float:
    if not rate_str or rate_str == "0/0":
        return 30.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            den_f = float(den)
            return float(num) / den_f if den_f > 0 else 30.0
        except ValueError:
            return 30.0
    try:
        return float(rate_str)
    except ValueError:
        return 30.0


def probe_video(video_path: str | Path) -> Dict[str, Any]:
    """Return video metadata (dimensions, fps, frame count, duration, audio)."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")

    ffprobe = get_ffprobe_path()
    if ffprobe:
        cmd = [
            ffprobe,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            data = json.loads(res.stdout)
            v_stream = next(
                (s for s in data.get("streams", []) if s.get("codec_type") == "video"),
                None,
            )
            a_stream = next(
                (s for s in data.get("streams", []) if s.get("codec_type") == "audio"),
                None,
            )
            if v_stream:
                width = int(v_stream.get("width", 0))
                height = int(v_stream.get("height", 0))
                # Handle mobile rotation metadata
                rotation = 0
                for sd in v_stream.get("side_data_list", []) or []:
                    if "rotation" in sd:
                        rotation = int(sd["rotation"])
                if not rotation and v_stream.get("tags", {}).get("rotate"):
                    rotation = int(v_stream["tags"]["rotate"])
                if abs(rotation) in (90, 270):
                    width, height = height, width

                fps = _parse_fps(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate", "30/1"))
                duration = float(v_stream.get("duration") or data.get("format", {}).get("duration") or 0.0)
                nb_frames = int(v_stream.get("nb_frames") or 0)
                if nb_frames <= 0 and duration > 0:
                    nb_frames = max(1, int(round(duration * fps)))

                return {
                    "path": str(path),
                    "name": path.name,
                    "width": width,
                    "height": height,
                    "fps": round(fps, 3),
                    "duration": round(duration, 3),
                    "num_frames": nb_frames,
                    "has_audio": a_stream is not None,
                    "codec": v_stream.get("codec_name", "unknown"),
                }

    # OpenCV fallback if ffprobe is unavailable
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    duration = num_frames / fps if fps > 0 else 0.0
    return {
        "path": str(path),
        "name": path.name,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "duration": round(duration, 3),
        "num_frames": num_frames,
        "has_audio": False,
        "codec": "unknown",
    }


def extract_frames_and_audio(
    video_path: str | Path,
    frames_dir: Path,
    audio_path: Path,
    preview_dir: Optional[Path] = None,
    preview_max_dim: int = 1280,
    jpeg_quality: int = 92,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """
    Extract full-res JPEG frames (00000.jpg ...) onto fast NVMe SSD,
    plus optional scaled preview frames and extracted AAC audio track.
    """
    meta = probe_video(video_path)
    frames_dir.mkdir(parents=True, exist_ok=True)
    if preview_dir:
        preview_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg = get_ffmpeg_path()
    total_expected = max(1, meta["num_frames"])

    if ffmpeg:
        if progress_cb:
            progress_cb(0.05, "Extracting HD frames to SSD cache...")
        # q:v 2 is near-lossless JPEG; %05d matches 00000.jpg indexing with -start_number 0
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-fps_mode",
            "passthrough",
            "-start_number",
            "0",
            "-q:v",
            "2",
            str(frames_dir / "%05d.jpg"),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg frame extraction failed: {res.stderr.strip()}")

        # Extract audio stream cleanly for remuxing during export
        if meta["has_audio"]:
            if progress_cb:
                progress_cb(0.65, "Extracting audio track...")
            a_cmd = [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
                "-vn",
                "-acodec",
                "aac",
                "-b:a",
                "192k",
                str(audio_path),
            ]
            subprocess.run(a_cmd, capture_output=True, text=True, check=False)
            meta["has_audio"] = audio_path.exists() and audio_path.stat().st_size > 0
    else:
        # Pure OpenCV fallback
        cap = cv2.VideoCapture(str(video_path))
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imwrite(
                str(frames_dir / f"{idx:05d}.jpg"),
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
            )
            idx += 1
            if progress_cb and idx % 10 == 0:
                progress_cb(min(0.65, 0.65 * idx / total_expected), f"Extracting frame {idx}...")
        cap.release()
        meta["has_audio"] = False

    frame_files = sorted(frames_dir.glob("*.jpg"))
    if not frame_files:
        raise RuntimeError("No frames could be extracted from the video.")

    sample = cv2.imread(str(frame_files[0]))
    if sample is None:
        raise RuntimeError("Failed to read extracted video frame.")
    h, w = sample.shape[:2]
    meta["width"] = w
    meta["height"] = h
    meta["num_frames"] = len(frame_files)
    meta["duration"] = round(len(frame_files) / max(meta["fps"], 0.001), 3)

    # Generate lightweight preview frames if video exceeds preview_max_dim
    need_preview = max(w, h) > preview_max_dim
    meta["has_preview_frames"] = False
    if preview_dir and need_preview:
        scale = preview_max_dim / float(max(w, h))
        pw = max(2, (int(round(w * scale)) // 2) * 2)
        ph = max(2, (int(round(h * scale)) // 2) * 2)
        meta["preview_width"] = pw
        meta["preview_height"] = ph
        meta["has_preview_frames"] = True
        if progress_cb:
            progress_cb(0.75, f"Generating smooth {pw}×{ph} preview frames...")
        for i, fp in enumerate(frame_files):
            img = cv2.imread(str(fp))
            if img is not None:
                small = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA)
                cv2.imwrite(
                    str(preview_dir / fp.name),
                    small,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 88],
                )
            if progress_cb and i % 25 == 0:
                progress_cb(0.75 + 0.23 * (i / len(frame_files)), f"Preview cache {i}/{len(frame_files)}...")
    else:
        meta["preview_width"] = w
        meta["preview_height"] = h

    if progress_cb:
        progress_cb(1.0, "Ready")
    return meta


def parse_hex_color_bgr(hex_color: str) -> Tuple[int, int, int]:
    s = (hex_color or "#00FF00").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    try:
        r = int(s[0:2], 16)
        g = int(s[2:4], 16)
        b = int(s[4:6], 16)
        return (b, g, r)
    except Exception:
        return (0, 255, 0)


def export_video_stream(
    output_path: Path,
    export_format: str,
    fps: float,
    width: int,
    height: int,
    num_frames: int,
    render_frame_fn: Callable[[int], np.ndarray],
    audio_path: Optional[Path] = None,
    trim_start: int = 0,
    trim_end: Optional[int] = None,
    quality: str = "high",
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """
    Stream full-resolution processed frames directly into FFmpeg with zero temp video bloat.

    Supported formats:
      - prores_4444     -> .mov (RGBA 10-bit alpha, industry standard for editors)
      - webm_vp9_alpha  -> .webm (VP9 YUVA420P alpha, lightweight transparent video)
      - green_screen    -> .mp4 (H.264 BGR)
      - blue_screen     -> .mp4 (H.264 BGR)
      - solid_color     -> .mp4 (H.264 BGR)
      - composite       -> .mp4 (H.264 BGR over custom image/video background)
      - alpha_matte     -> .mp4 (H.264 grayscale matte track)
      - png_sequence    -> folder (RGBA PNGs + optional .zip)
    """
    start_f = max(0, int(trim_start))
    end_f = min(num_frames - 1, int(trim_end if trim_end is not None else num_frames - 1))
    total = max(1, end_f - start_f + 1)
    has_audio = bool(audio_path and audio_path.exists() and audio_path.stat().st_size > 0)
    trim_start_s = start_f / max(fps, 0.001)
    trim_dur_s = total / max(fps, 0.001)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # PNG Sequence export
    if export_format == "png_sequence":
        seq_dir = output_path.with_suffix("") if output_path.suffix else output_path
        seq_dir.mkdir(parents=True, exist_ok=True)
        for i, frame_idx in enumerate(range(start_f, end_f + 1)):
            if cancel_event and cancel_event.is_set():
                raise RuntimeError("Export cancelled by user.")
            rgba = render_frame_fn(frame_idx)  # BGRA expected
            cv2.imwrite(str(seq_dir / f"frame_{i:05d}.png"), rgba)
            if progress_cb:
                progress_cb((i + 1) / total, f"Saving PNG {i + 1}/{total}")
        return {"output_path": str(seq_dir), "frames_exported": total, "format": export_format}

    ffmpeg = get_ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg is not installed or could not be found. Run Setup.bat or install FFmpeg via 'winget install Gyan.FFmpeg'."
        )

    is_alpha = export_format in ("prores_4444", "webm_vp9_alpha")
    pix_fmt_in = "bgra" if is_alpha else "bgr24"

    # Ensure even dimensions for H.264 / VP9 YUV420
    out_w = width if is_alpha and export_format == "prores_4444" else (width // 2) * 2
    out_h = height if is_alpha and export_format == "prores_4444" else (height // 2) * 2

    crf_map = {"draft": "24", "balanced": "20", "high": "16"}
    crf = crf_map.get(quality, "18")

    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix_fmt_in,
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{fps}",
        "-i",
        "-",
    ]

    if has_audio:
        cmd += ["-ss", f"{trim_start_s:.4f}", "-t", f"{trim_dur_s:.4f}", "-i", str(audio_path)]

    if export_format == "prores_4444":
        if output_path.suffix.lower() != ".mov":
            output_path = output_path.with_suffix(".mov")
        cmd += [
            "-c:v",
            "prores_ks",
            "-profile:v",
            "4444",
            "-pix_fmt",
            "yuva444p10le",
            "-vendor",
            "apl0",
        ]
        if has_audio:
            cmd += ["-c:a", "pcm_s16le"]
    elif export_format == "webm_vp9_alpha":
        if output_path.suffix.lower() != ".webm":
            output_path = output_path.with_suffix(".webm")
        cmd += [
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuva420p",
            "-crf",
            crf,
            "-b:v",
            "0",
            "-row-mt",
            "1",
            "-auto-alt-ref",
            "0",
        ]
        if has_audio:
            cmd += ["-c:a", "libopus", "-b:a", "128k"]
    else:
        if output_path.suffix.lower() != ".mp4":
            output_path = output_path.with_suffix(".mp4")
        cmd += [
            "-c:v",
            "libx264",
            "-preset",
            "medium" if quality != "draft" else "veryfast",
            "-crf",
            crf,
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]
        if has_audio:
            cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]

    cmd.append(str(output_path))

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i, frame_idx in enumerate(range(start_f, end_f + 1)):
            if cancel_event and cancel_event.is_set():
                proc.kill()
                if output_path.exists():
                    output_path.unlink(missing_ok=True)
                raise RuntimeError("Export cancelled by user.")
            frame = render_frame_fn(frame_idx)
            if frame.shape[1] != out_w or frame.shape[0] != out_h:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            if progress_cb and (i % 2 == 0 or i == total - 1):
                progress_cb((i + 1) / total, f"Encoding frame {i + 1}/{total}")
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg export error: {stderr.strip()}")
    except Exception:
        if proc.poll() is None:
            proc.kill()
        raise

    return {
        "output_path": str(output_path),
        "frames_exported": total,
        "format": export_format,
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 2) if output_path.exists() else 0,
    }
