# CustomBG Studio — Local AI Custom Background Remover

A standalone, private, 100% local desktop replacement for **CapCut Desktop → Video → Remove BG → Custom removal**, tuned specifically for laptops with **6 GB VRAM (e.g., RTX 3050) and 12 GB RAM** working on **short HD clips (5–20s)**.

## Features
- **Smart Brush & Smart Eraser (Meta SAM 2.1):** Loosely paint across *any* subject (person, car, mountain, pet, product) and the AI snaps immediately to object edges. Works on the very first and last frame too.
- **Manual Brush & Manual Eraser:** Direct pixel-level override with adjustable size and softness/hardness.
- **Multi-Frame Tracking & Keyframes:** Scrub anywhere, paint a correction, and propagate forward & backward across the clip. Keyframe diamonds appear directly on the timeline.
- **Hair & Fine-Edge Matting (MatAnyone 2 + Fast Guided Filter):** Turn hard binary masks into smooth soft alpha mattes that preserve hair, fur, trees, and motion blur—with automatic VRAM unloading & OOM downscaling for 6 GB GPUs.
- **Non-Destructive Mask Controls:** Feather, Expand/Contract, Edge Smoothing, Temporal Anti-Flicker, Invert Mask, and optional Outline/Stroke & Glow.
- **Preview Modes:** Translucent Overlay, Checkerboard Transparency, Solid Green/Blue Screen, Custom Image/Video Background, and Before/After Split Compare.
- **Pro Exports (audio & FPS preserved):**
  - Transparent Video (`.mov` ProRes 4444 or `.webm` VP9 Alpha)
  - Green / Blue / Custom Color Screen (`.mp4`)
  - Composited Video over Image or Video Background (`.mp4`)
  - Grayscale Alpha Matte Video (`.mp4`) & PNG Sequence with Alpha

## One-Time Setup
1. Double-click **`Setup.bat`**.
   It will check Python/FFmpeg, create a local `.venv`, install PyTorch (CUDA), SAM 2.1, MatAnyone 2, FastAPI, PyWebView, download the `sam2.1_hiera_small` checkpoint, build the React UI (if Node.js is present; prebuilt `frontend/dist` is already included), and offer a Desktop shortcut.

## Daily Use (One-Click Standalone)
- Double-click **`Launch CustomBG.bat`** (or the **`CustomBG Studio`** Desktop shortcut).
- It opens a clean standalone desktop window—no browser tabs, no cloud uploads, no paywalls. Closing the window cleanly shuts down the local AI server.

## Keyboard Shortcuts
| Key | Action |
|-----|--------|
| `Space` | Play / Pause |
| `←` / `→` | Previous / Next frame |
| `B` | Smart Brush |
| `E` | Smart Eraser |
| `M` | Manual Brush |
| `X` | Manual Eraser |
| `[` / `]` | Decrease / Increase brush size |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo |
| `Scroll` | Zoom canvas (hold `Space` + drag or Middle-drag to pan) |
| `P` | Track / Propagate across clip |
| `I` | Invert mask |
