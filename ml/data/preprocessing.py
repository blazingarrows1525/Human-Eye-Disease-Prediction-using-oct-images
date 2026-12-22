"""Pure NumPy/PIL retinal-band ROI cropping and aspect-preserving OCT preprocessing.

Zero PyTorch dependency so training (`ml/`) and lean serverless inference (`apps/api/`)
execute the exact same transformation byte-for-byte with zero training/serving skew.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def parse_hw(image_size: int | tuple[int, int] | list[int]) -> tuple[int, int]:
    if isinstance(image_size, int):
        return (image_size, image_size)
    if len(image_size) != 2:
        raise ValueError(f"Expected int or (H, W) pair for image_size, got {image_size!r}")
    return (int(image_size[0]), int(image_size[1]))


def _trim_uniform_white_borders(arr: np.ndarray, mean_thr: float = 247.0, std_thr: float = 10.0) -> np.ndarray:
    gray = arr.mean(axis=2) if arr.ndim == 3 else arr.astype(np.float32)
    h, w = gray.shape
    if h < 32 or w < 32:
        return arr

    row_is_white = (gray.mean(axis=1) >= mean_thr) & (gray.std(axis=1) <= std_thr)
    col_is_white = (gray.mean(axis=0) >= mean_thr) & (gray.std(axis=0) <= std_thr)

    y_keep = np.flatnonzero(~row_is_white)
    x_keep = np.flatnonzero(~col_is_white)
    if len(y_keep) < h * 0.25 or len(x_keep) < w * 0.25:
        return arr
    return arr[y_keep[0] : y_keep[-1] + 1, x_keep[0] : x_keep[-1] + 1]


def crop_retinal_band(image: Image.Image) -> Image.Image:
    """Trim pure-white scanner borders and dead black vitreous margins around the retina."""
    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    arr = _trim_uniform_white_borders(arr)
    gray = arr.mean(axis=2).astype(np.float32)
    h, w = gray.shape
    if h < 48 or w < 48:
        return Image.fromarray(arr)

    # Row p92 catches bright ILM/RPE boundaries even against dark vitreous margins.
    row_p92 = np.percentile(gray, 92, axis=1)
    # 1D box smoothing removes single-line scan artifacts.
    kernel = max(3, min(11, h // 48 | 1))
    smooth = np.convolve(row_p92, np.ones(kernel, dtype=np.float32) / kernel, mode="same")
    threshold = max(24.0, float(np.median(smooth)) * 0.42)
    active = smooth >= threshold

    # Find longest contiguous active vertical band spanning the retinal slab.
    best_start, best_end = 0, h
    best_len = 0
    cur_start: int | None = None
    for y, flag in enumerate(active):
        if flag and cur_start is None:
            cur_start = y
        elif not flag and cur_start is not None:
            length = y - cur_start
            if length > best_len:
                best_len = length
                best_start, best_end = cur_start, y
            cur_start = None
    if cur_start is not None:
        length = h - cur_start
        if length > best_len:
            best_len = length
            best_start, best_end = cur_start, h

    y0, y1 = 0, h
    if 0.22 * h <= best_len <= 0.90 * h:
        # Preserve generous margin above ILM (ERM/cysts/vitreous traction) and below RPE/choroid.
        pad_top = round(best_len * 0.24)
        pad_bot = round(best_len * 0.20)
        y0 = max(0, best_start - pad_top)
        y1 = min(h, best_end + pad_bot)

    # Trim dead pure-black side columns only (never crop retinal width aggressively).
    col_p95 = np.percentile(gray[y0:y1], 95, axis=0)
    x_active = np.flatnonzero(col_p95 >= 14.0)
    x0, x1 = 0, w
    if len(x_active) >= 0.45 * w:
        x0 = max(0, int(x_active[0]) - 8)
        x1 = min(w, int(x_active[-1]) + 9)

    cropped = arr[y0:y1, x0:x1]
    return Image.fromarray(cropped)


def resize_and_letterbox(
    image: Image.Image,
    target_hw: tuple[int, int],
    *,
    pad_value: int = 0,
    resample: int = Image.Resampling.BICUBIC,
) -> Image.Image:
    """Resize preserving aspect ratio and center-pad onto a (H, W) canvas (no squishing!)."""
    target_h, target_w = target_hw
    rgb = image.convert("RGB")
    src_w, src_h = rgb.size
    if src_w == 0 or src_h == 0:
        return Image.new("RGB", (target_w, target_h), color=(pad_value, pad_value, pad_value))

    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(1, min(target_w, round(src_w * scale)))
    new_h = max(1, min(target_h, round(src_h * scale)))
    resized = rgb.resize((new_w, new_h), resample)

    canvas = Image.new("RGB", (target_w, target_h), color=(pad_value, pad_value, pad_value))
    offset_x = (target_w - new_w) // 2
    offset_y = (target_h - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


def preprocess_oct_pil(
    image: Image.Image,
    target_hw: int | tuple[int, int] | list[int],
    mode: str = "retinal_roi_letterbox",
) -> Image.Image:
    """Canonical OCT preprocessing entrypoint shared by train, eval, export, and API."""
    hw = parse_hw(target_hw)
    if mode == "retinal_roi_letterbox":
        roi = crop_retinal_band(image)
        return resize_and_letterbox(roi, hw, pad_value=0, resample=Image.Resampling.BICUBIC)
    if mode == "letterbox":
        return resize_and_letterbox(image, hw, pad_value=0, resample=Image.Resampling.BICUBIC)
    # Legacy naive direct stretch fallback for v2.0.0 backward compatibility.
    return image.convert("RGB").resize((hw[1], hw[0]), Image.Resampling.BILINEAR)
