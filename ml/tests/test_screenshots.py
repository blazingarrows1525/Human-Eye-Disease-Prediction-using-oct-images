"""People upload screenshots. The scan inside one has to reach the model looking as it would on its own."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ml.data.preprocessing import crop_retinal_band_with_box, find_scan_on_screen


@pytest.fixture(scope="module")
def scan() -> Image.Image:
    """Speckle on black with one bright, curved band, 600 x 240."""
    rng = np.random.default_rng(5)
    y, x = np.mgrid[0:240, 0:600]
    band = np.exp(-(((y - 110 - 18 * np.cos(x / 95)) / 26) ** 2)) * 170
    speckled = band * rng.uniform(0.6, 1.2, y.shape) + rng.uniform(4, 22, y.shape)
    return Image.fromarray(np.clip(speckled, 0, 255).astype(np.uint8))


def on_screen(
    scan: Image.Image, size: tuple[int, int], at: tuple[int, int], background: tuple[int, int, int]
) -> Image.Image:
    screen = Image.new("RGB", size, background)
    screen.paste(scan.convert("RGB"), at)
    return screen


def assert_same_crop(screen: Image.Image, scan: Image.Image, at: tuple[int, int], slack: int = 0) -> None:
    alone, (x0, y0, x1, y1), _ = crop_retinal_band_with_box(scan)
    found, box, size = crop_retinal_band_with_box(screen)
    assert size == screen.size
    assert box == pytest.approx((x0 + at[0], y0 + at[1], x1 + at[0], y1 + at[1]), abs=slack)
    if not slack:
        assert np.array_equal(np.asarray(found), np.asarray(alone))


def test_a_scan_in_a_gray_viewer_window_is_found(scan: Image.Image) -> None:
    screen = on_screen(scan, (900, 560), (170, 180), (40, 42, 48))
    draw = ImageDraw.Draw(screen)
    draw.text((20, 14), "File   Edit   View   Patient 0042   OD macula", fill=(230, 230, 230))
    draw.rectangle((20, 520, 180, 540), fill=(90, 120, 200))
    assert_same_crop(screen, scan, (170, 180))


def test_a_saved_screenshot_survives_jpeg_noise(scan: Image.Image) -> None:
    buffer = BytesIO()
    on_screen(scan, (900, 560), (170, 180), (225, 228, 232)).save(buffer, format="JPEG", quality=80)
    assert_same_crop(Image.open(buffer), scan, (170, 180), slack=9)


def test_a_tall_phone_screenshot_with_black_bars_is_found(scan: Image.Image) -> None:
    assert_same_crop(on_screen(scan, (600, 1100), (0, 400), (0, 0, 0)), scan, (0, 400))


def test_dark_quiet_rows_of_a_real_scan_are_not_mistaken_for_a_background(scan: Image.Image) -> None:
    rng = np.random.default_rng(9)
    deep = np.asarray(on_screen(scan, (600, 480), (0, 0), (0, 0, 0)).convert("L")).copy()
    deep[240:] = np.clip(rng.normal(8, 2.5, (240, 600)), 0, 255)
    assert find_scan_on_screen(deep.astype(np.float32)) == (0, 0, 600, 480)


def test_a_scan_with_a_thin_black_edge_is_left_alone(scan: Image.Image) -> None:
    edged = on_screen(scan, (612, 252), (6, 6), (0, 0, 0))
    _, (x0, y0, x1, y1), _ = crop_retinal_band_with_box(edged)
    assert x1 - x0 > 560
    assert y1 - y0 > 100
