"""Non-destructive mask refinement, edge cleanup, despill, stroke/glow & compositing."""

from __future__ import annotations

from typing import Dict, Any, Optional, Tuple

import cv2
import numpy as np

from .video_io import parse_hex_color_bgr


DEFAULT_SETTINGS: Dict[str, Any] = {
    "invert": False,
    "expand": 0,              # -20..+20 px
    "feather": 1.5,           # 0..30 px
    "edge_smooth": 0.0,       # 0..10 (edge-aware bilateral smoothing)
    "temporal_smooth": 0.0,   # 0..0.7 (blend with neighboring masks to kill flicker)
    "despill": False,         # Remove background halo fringe on semi-transparent edges
    "stroke_enabled": False,
    "stroke_width": 4,        # 1..30 px
    "stroke_color": "#ffffff",
    "stroke_opacity": 1.0,
    "glow_enabled": False,
    "glow_radius": 18,        # 2..60 px
    "glow_color": "#00e5a0",
    "glow_intensity": 0.7,    # 0..1
    "bg_color": "#00b140",    # Default chroma green for solid color exports
    "overlay_color": "#00e5a0",
    "overlay_opacity": 0.45,
}


def guided_edge_refine(frame_bgr: np.ndarray, mask_u8: np.ndarray, radius: int = 4, eps: float = 1e-3) -> np.ndarray:
    """
    Fast, zero-VRAM edge-aware alpha refinement using a narrow-band joint guided filter.
    Produces noticeably softer hair/clothing edges than a raw binary SAM mask.
    """
    if mask_u8 is None or mask_u8.size == 0:
        return mask_u8

    h, w = mask_u8.shape[:2]
    if frame_bgr.shape[:2] != (h, w):
        guide = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)
    else:
        guide = frame_bgr

    # Compute narrow band around the mask boundary so interiors stay solid 255 / exteriors stay 0
    k = max(3, radius * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dilated = cv2.dilate(mask_u8, kernel, iterations=1)
    eroded = cv2.erode(mask_u8, kernel, iterations=1)
    band = (dilated > 0) & (eroded < 255)
    if not np.any(band):
        return mask_u8

    g = cv2.cvtColor(guide, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    p = mask_u8.astype(np.float32) / 255.0
    win = (k, k)

    mean_g = cv2.boxFilter(g, cv2.CV_32F, win)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, win)
    mean_gp = cv2.boxFilter(g * p, cv2.CV_32F, win)
    cov_gp = mean_gp - mean_g * mean_p

    mean_gg = cv2.boxFilter(g * g, cv2.CV_32F, win)
    var_g = mean_gg - mean_g * mean_g

    a = cov_gp / (var_g + eps)
    b = mean_p - a * mean_g
    mean_a = cv2.boxFilter(a, cv2.CV_32F, win)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, win)
    q = np.clip(mean_a * g + mean_b, 0.0, 1.0)

    out = p.copy()
    out[band] = q[band]
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def refine_alpha(
    mask_u8: np.ndarray,
    frame_bgr: Optional[np.ndarray],
    settings: Dict[str, Any],
    neighbor_masks: Optional[Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = None,
) -> np.ndarray:
    """Apply non-destructive mask refinement sliders (invert, expand, edge smooth, feather, temporal)."""
    alpha = mask_u8.copy()

    # Optional temporal anti-flicker blend across adjacent frames (center weighted)
    t_smooth = float(settings.get("temporal_smooth", 0.0) or 0.0)
    if t_smooth > 0.001 and neighbor_masks is not None:
        prev_m, next_m = neighbor_masks
        acc = alpha.astype(np.float32)
        w_sum = 1.0
        half = min(0.45, t_smooth * 0.6)
        if prev_m is not None and prev_m.shape == alpha.shape:
            acc += prev_m.astype(np.float32) * half
            w_sum += half
        if next_m is not None and next_m.shape == alpha.shape:
            acc += next_m.astype(np.float32) * half
            w_sum += half
        alpha = np.clip(acc / w_sum, 0, 255).astype(np.uint8)

    if settings.get("invert", False):
        alpha = 255 - alpha

    # Expand / Contract (offset)
    expand = int(settings.get("expand", 0) or 0)
    if expand != 0:
        r = abs(expand)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r * 2 + 1, r * 2 + 1))
        alpha = cv2.dilate(alpha, k, iterations=1) if expand > 0 else cv2.erode(alpha, k, iterations=1)

    # Edge-aware smoothing (keeps hard corners crisp while removing stair-stepping)
    edge_smooth = float(settings.get("edge_smooth", 0.0) or 0.0)
    if edge_smooth > 0.05 and frame_bgr is not None:
        rad = max(2, min(10, int(round(edge_smooth))))
        alpha = guided_edge_refine(frame_bgr, alpha, radius=rad, eps=0.002 + 0.0015 * edge_smooth)

    # Soft Gaussian feather
    feather = float(settings.get("feather", 0.0) or 0.0)
    if feather > 0.05:
        sigma = feather * 0.55
        ksize = max(3, int(round(sigma * 6)) | 1)
        alpha = cv2.GaussianBlur(alpha, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)

    return alpha


def _decontaminate_edges(frame_bgr: np.ndarray, alpha_f: np.ndarray) -> np.ndarray:
    """Simple foreground color decontamination along semi-transparent edges to reduce halo fringe."""
    fg = frame_bgr.astype(np.float32)
    edge = (alpha_f > 0.02) & (alpha_f < 0.92)
    if not np.any(edge):
        return fg

    # Estimate local pure foreground color by weighting neighbors with high alpha
    solid = (alpha_f > 0.85).astype(np.float32)
    w_blur = cv2.GaussianBlur(solid, (15, 15), 4.0)
    out = fg.copy()
    for c in range(3):
        fg_num = cv2.GaussianBlur(fg[:, :, c] * solid, (15, 15), 4.0)
        est = np.where(w_blur > 0.05, fg_num / np.maximum(w_blur, 1e-4), fg[:, :, c])
        blend = np.clip((1.0 - alpha_f) * 1.15, 0.0, 0.85)
        out[:, :, c] = np.where(edge, fg[:, :, c] * (1.0 - blend) + est * blend, fg[:, :, c])
    return np.clip(out, 0, 255)


def _compute_effects_layer(alpha_u8: np.ndarray, settings: Dict[str, Any]) -> Optional[np.ndarray]:
    """Return optional BGRA stroke + glow layer drawn BEHIND the subject."""
    use_stroke = bool(settings.get("stroke_enabled", False))
    use_glow = bool(settings.get("glow_enabled", False))
    if not use_stroke and not use_glow:
        return None

    h, w = alpha_u8.shape[:2]
    layer = np.zeros((h, w, 4), dtype=np.float32)  # BGR + A in 0..1

    # Glow first (furthest back)
    if use_glow:
        g_rad = max(2, min(80, int(settings.get("glow_radius", 18) or 18)))
        g_int = float(np.clip(settings.get("glow_intensity", 0.7), 0.0, 1.0))
        g_bgr = np.array(parse_hex_color_bgr(settings.get("glow_color", "#00e5a0")), dtype=np.float32)
        ksize = max(3, (g_rad * 2) | 1)
        glow_a = cv2.GaussianBlur(alpha_u8.astype(np.float32) / 255.0, (ksize, ksize), g_rad * 0.55)
        glow_a = np.clip(glow_a * 1.8 * g_int, 0.0, 1.0)
        layer[:, :, :3] = g_bgr
        layer[:, :, 3] = glow_a

    # Crisp Stroke on top of glow
    if use_stroke:
        s_w = max(1, min(40, int(settings.get("stroke_width", 4) or 4)))
        s_op = float(np.clip(settings.get("stroke_opacity", 1.0), 0.0, 1.0))
        s_bgr = np.array(parse_hex_color_bgr(settings.get("stroke_color", "#ffffff")), dtype=np.float32)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s_w * 2 + 1, s_w * 2 + 1))
        dil = cv2.dilate(alpha_u8, kernel, iterations=1)
        dil = cv2.GaussianBlur(dil, (3, 3), 0.6)
        s_a = (dil.astype(np.float32) / 255.0) * s_op
        # Alpha-over onto layer
        inv_sa = 1.0 - s_a
        out_a = s_a + layer[:, :, 3] * inv_sa
        safe_a = np.maximum(out_a, 1e-6)
        layer[:, :, :3] = (s_bgr * s_a[:, :, None] + layer[:, :, :3] * layer[:, :, 3:4] * inv_sa[:, :, None]) / safe_a[:, :, None]
        layer[:, :, 3] = out_a

    return layer


def composite_to_bgra(
    frame_bgr: np.ndarray,
    alpha_u8: np.ndarray,
    settings: Dict[str, Any],
) -> np.ndarray:
    """Return full-res straight-alpha BGRA frame (with optional despill, stroke & glow)."""
    h, w = frame_bgr.shape[:2]
    if alpha_u8.shape[:2] != (h, w):
        alpha_u8 = cv2.resize(alpha_u8, (w, h), interpolation=cv2.INTER_LINEAR)

    alpha_f = alpha_u8.astype(np.float32) / 255.0
    fg = _decontaminate_edges(frame_bgr, alpha_f) if settings.get("despill", False) else frame_bgr.astype(np.float32)

    fx = _compute_effects_layer(alpha_u8, settings)
    if fx is None:
        return np.dstack([np.clip(fg, 0, 255).astype(np.uint8), alpha_u8])

    # Composite subject over stroke/glow layer in straight alpha
    fx_a = fx[:, :, 3]
    out_a = alpha_f + fx_a * (1.0 - alpha_f)
    safe_a = np.maximum(out_a, 1e-6)
    out_bgr = (fg * alpha_f[:, :, None] + fx[:, :, :3] * fx_a[:, :, None] * (1.0 - alpha_f[:, :, None])) / safe_a[:, :, None]
    return np.dstack([np.clip(out_bgr, 0, 255).astype(np.uint8), np.clip(out_a * 255.0, 0, 255).astype(np.uint8)])


def composite_over_background(
    frame_bgr: np.ndarray,
    alpha_u8: np.ndarray,
    settings: Dict[str, Any],
    bg_bgr: Optional[np.ndarray] = None,
    bg_color_hex: Optional[str] = None,
) -> np.ndarray:
    """Composite cutout (plus optional stroke/glow) over an image/video frame or solid color."""
    h, w = frame_bgr.shape[:2]
    if bg_bgr is not None:
        if bg_bgr.shape[:2] != (h, w):
            # Cover-crop resize so aspect ratio never stretches awkwardly
            bh, bw = bg_bgr.shape[:2]
            scale = max(w / max(bw, 1), h / max(bh, 1))
            nw, nh = int(round(bw * scale)), int(round(bh * scale))
            resized = cv2.resize(bg_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
            x0 = max(0, (nw - w) // 2)
            y0 = max(0, (nh - h) // 2)
            bg = resized[y0 : y0 + h, x0 : x0 + w].astype(np.float32)
        else:
            bg = bg_bgr.astype(np.float32)
    else:
        bgr = parse_hex_color_bgr(bg_color_hex or settings.get("bg_color", "#00b140"))
        bg = np.empty((h, w, 3), dtype=np.float32)
        bg[:, :] = bgr

    bgra = composite_to_bgra(frame_bgr, alpha_u8, settings)
    a = bgra[:, :, 3:4].astype(np.float32) / 255.0
    out = bgra[:, :, :3].astype(np.float32) * a + bg * (1.0 - a)
    return np.clip(out, 0, 255).astype(np.uint8)
