"""Pure NumPy/PIL retinal-band ROI cropping and aspect-preserving OCT preprocessing.

Zero PyTorch dependency so training (`ml/`) and lean serverless inference (`apps/api/`)
execute the exact same transformation byte-for-byte with zero training/serving skew.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

# Software paints its backgrounds in one color. Even the darkest rows of a real scan vary more than this.
FLAT = 1.5


def parse_hw(image_size: int | tuple[int, int] | list[int]) -> tuple[int, int]:
    if isinstance(image_size, int):
        return (image_size, image_size)
    if len(image_size) != 2:
        raise ValueError(f"Expected int or (H, W) pair for image_size, got {image_size!r}")
    return (int(image_size[0]), int(image_size[1]))


def _longest_run(keep: np.ndarray) -> tuple[int, int]:
    """Start and end of the longest stretch of True."""
    edges = np.flatnonzero(np.diff(np.concatenate(([False], keep, [False])).astype(np.int8)))
    starts, ends = edges[::2], edges[1::2]
    if not len(starts):
        return 0, 0
    best = int((ends - starts).argmax())
    return int(starts[best]), int(ends[best])


def find_scan_on_screen(gray: np.ndarray) -> tuple[int, int, int, int]:
    """Where the scan sits in a screenshot, as (x0, y0, x1, y1). Anything else is returned whole.

    A screenshot has rows of one flat color above and below the scan. White ones are trimmed later, and thin black
    ones are left alone, because plenty of untouched scans have them.
    """
    h, w = gray.shape
    whole = (0, 0, w, h)
    flat = gray.std(axis=1) <= FLAT
    if not flat.any():
        return whole
    background = int(np.bincount(gray[flat].mean(axis=1).round().astype(int)).argmax())
    if background >= 247 or flat.mean() < (0.35 if background < 20 else 0.04):
        return whole
    y0, y1 = _longest_run(~flat)
    block = gray[y0:y1]
    if y1 - y0 < max(48, 0.15 * h):
        return whole
    x0, x1 = _longest_run(~((block.std(axis=0) <= FLAT) & (np.abs(block.mean(axis=0) - background) <= 8)))
    if x1 - x0 < max(48, 0.25 * w):
        return whole
    return x0, y0, x1, y1


def crop_retinal_band_with_box(image: Image.Image) -> tuple[Image.Image, tuple[int, int, int, int], tuple[int, int]]:
    """Cut out the retina, returning (crop, (x0,y0,x1,y1), (w,h)) with the box in the pixels of ``image``."""
    rgb = image.convert("RGB")
    left, top, right, bottom = find_scan_on_screen(np.asarray(rgb, dtype=np.float32).mean(axis=2))
    crop, (x0, y0, x1, y1) = _crop_retinal_band(np.asarray(rgb, dtype=np.uint8)[top:bottom, left:right])
    return crop, (left + x0, top + y0, left + x1, top + y1), rgb.size


def _crop_retinal_band(arr: np.ndarray) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Trim pure-white borders and dead black vitreous margins."""
    orig_h, orig_w = arr.shape[:2]

    # Track white-border offsets so CAM overlays map accurately back to original coordinates.
    wy0, wy1, wx0, wx1 = 0, orig_h, 0, orig_w
    gray_full = arr.mean(axis=2)
    if orig_h >= 32 and orig_w >= 32:
        row_is_white = (gray_full.mean(axis=1) >= 247.0) & (gray_full.std(axis=1) <= 10.0)
        col_is_white = (gray_full.mean(axis=0) >= 247.0) & (gray_full.std(axis=0) <= 10.0)
        y_keep = np.flatnonzero(~row_is_white)
        x_keep = np.flatnonzero(~col_is_white)
        if len(y_keep) >= orig_h * 0.25 and len(x_keep) >= orig_w * 0.25:
            wy0, wy1 = int(y_keep[0]), int(y_keep[-1]) + 1
            wx0, wx1 = int(x_keep[0]), int(x_keep[-1]) + 1
    arr = arr[wy0:wy1, wx0:wx1]
    gray = arr.mean(axis=2).astype(np.float32)
    h, w = gray.shape
    if h < 48 or w < 48:
        return Image.fromarray(arr), (wx0, wy0, wx1, wy1)

    row_p92 = np.percentile(gray, 92, axis=1)
    kernel = max(3, min(11, h // 48 | 1))
    smooth = np.convolve(row_p92, np.ones(kernel, dtype=np.float32) / kernel, mode="same")
    threshold = max(24.0, float(np.median(smooth)) * 0.42)
    active = smooth >= threshold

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
        pad_top = round(best_len * 0.24)
        pad_bot = round(best_len * 0.20)
        y0 = max(0, best_start - pad_top)
        y1 = min(h, best_end + pad_bot)

    col_p95 = np.percentile(gray[y0:y1], 95, axis=0)
    x_active = np.flatnonzero(col_p95 >= 14.0)
    x0, x1 = 0, w
    if len(x_active) >= 0.45 * w:
        x0 = max(0, int(x_active[0]) - 8)
        x1 = min(w, int(x_active[-1]) + 9)

    cropped = arr[y0:y1, x0:x1]
    return Image.fromarray(cropped), (wx0 + x0, wy0 + y0, wx0 + x1, wy0 + y1)


def crop_retinal_band(image: Image.Image) -> Image.Image:
    """Trim pure-white scanner borders and dead black vitreous margins around the retina."""
    cropped, _, _ = crop_retinal_band_with_box(image)
    return cropped


def resize_and_letterbox_with_box(
    image: Image.Image,
    target_hw: tuple[int, int],
    *,
    pad_value: int = 0,
    resample: int = Image.Resampling.BICUBIC,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Resize preserving aspect ratio, returning (canvas, (ox, oy, ox+new_w, oy+new_h))."""
    target_h, target_w = target_hw
    rgb = image.convert("RGB")
    src_w, src_h = rgb.size
    if src_w == 0 or src_h == 0:
        empty = Image.new("RGB", (target_w, target_h), color=(pad_value, pad_value, pad_value))
        return empty, (0, 0, target_w, target_h)

    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(1, min(target_w, round(src_w * scale)))
    new_h = max(1, min(target_h, round(src_h * scale)))
    resized = rgb.resize((new_w, new_h), resample)

    canvas = Image.new("RGB", (target_w, target_h), color=(pad_value, pad_value, pad_value))
    offset_x = (target_w - new_w) // 2
    offset_y = (target_h - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas, (offset_x, offset_y, offset_x + new_w, offset_y + new_h)


def resize_and_letterbox(
    image: Image.Image,
    target_hw: tuple[int, int],
    *,
    pad_value: int = 0,
    resample: int = Image.Resampling.BICUBIC,
) -> Image.Image:
    """Resize preserving aspect ratio and center-pad onto a (H, W) canvas (no squishing!)."""
    canvas, _ = resize_and_letterbox_with_box(image, target_hw, pad_value=pad_value, resample=resample)
    return canvas


def preprocess_oct_pil_with_meta(
    image: Image.Image,
    target_hw: int | tuple[int, int] | list[int],
    mode: str = "retinal_roi_letterbox",
) -> tuple[Image.Image, tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Return (prepared_pil, roi_box_in_orig, content_box_in_canvas) for exact CAM alignment."""
    hw = parse_hw(target_hw)
    w, h = image.size
    if mode == "retinal_roi_letterbox":
        roi, roi_box, _ = crop_retinal_band_with_box(image)
        canvas, content_box = resize_and_letterbox_with_box(roi, hw, pad_value=0, resample=Image.Resampling.BICUBIC)
        return canvas, roi_box, content_box
    if mode == "letterbox":
        canvas, content_box = resize_and_letterbox_with_box(image, hw, pad_value=0, resample=Image.Resampling.BICUBIC)
        return canvas, (0, 0, w, h), content_box
    stretched = image.convert("RGB").resize((hw[1], hw[0]), Image.Resampling.BILINEAR)
    return stretched, (0, 0, w, h), (0, 0, hw[1], hw[0])


def preprocess_oct_pil(
    image: Image.Image,
    target_hw: int | tuple[int, int] | list[int],
    mode: str = "retinal_roi_letterbox",
) -> Image.Image:
    """Canonical OCT preprocessing entrypoint shared by train, eval, export, and API."""
    prepared, _, _ = preprocess_oct_pil_with_meta(image, target_hw, mode=mode)
    return prepared
