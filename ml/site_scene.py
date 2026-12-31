"""Pictures for the opening scene of the website, made from the photos the site already shows.

One warm light from the upper left falls on everything: the iris in the middle, the wall behind it, the retina and the
scan inside, and the blurred things close to the camera. The wall takes its color, its mottling and its grain from the
iris photo, so nothing in the scene comes from anywhere else.

    python ml/site_scene.py
"""

from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image

PUBLIC = Path(__file__).parents[1] / "apps/web/public"
OUT = PUBLIC / "opening"
WARM = np.array([1.16, 0.96, 0.66])
LIGHT = np.array([-0.60, -0.60, 0.53])
#: The page's own dark color, which the wall fades into at its edges. The same hue as the photo's deepest brown.
DARK = np.array([14, 12, 7])


def linear(srgb):
    return (np.asarray(srgb, dtype=np.float64) / 255) ** 2.2


def smooth(low, high, x):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def grid(height, width):
    """Coordinates from -1 to 1, y down."""
    return np.meshgrid(np.linspace(-1, 1, width), np.linspace(-1, 1, height))


def picture(light, alpha=None):
    """Back to sRGB. Bright parts bend over gently instead of clipping."""
    light = light / (1 + 0.18 * light)
    channels = np.clip(light, 0, 1) ** (1 / 2.2) * 255
    if alpha is not None:
        channels = np.dstack([channels, np.clip(alpha, 0, 1) * 255])
    return Image.fromarray(channels.round().astype(np.uint8))


def save(image, name, quality=84):
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{name}.webp"
    image.save(path, quality=quality, method=6, alpha_quality=90)
    print(f"{path.name:22} {image.size} {path.stat().st_size // 1024} KB")


def iris():
    photo = linear(Image.open(PUBLIC / "eye/iris-2048.webp").convert("RGB"))
    x, y = grid(*photo.shape[:2])
    r = np.hypot(x, y)
    # The cornea is a dome, so one side of it turns away from the light.
    normal = np.dstack([0.82 * x, 0.82 * y, np.sqrt(np.clip(1 - 0.67 * r**2, 0, 1))])
    lit = np.clip(normal @ LIGHT, 0, None)
    rim = 1 - 0.82 * smooth(0.80, 0.985, r)
    light = photo * (0.035 + 1.75 * lit**1.7 * rim)[..., None] * WARM
    sheen = np.exp(-(((x + 0.40) / 0.30) ** 2 + ((y + 0.46) / 0.20) ** 2))
    light += 0.045 * sheen[..., None] * WARM
    image = picture(light, 1 - smooth(0.972, 0.995, r))
    save(image, "iris-2048", 82)
    save(image.resize((1200, 1200), Image.LANCZOS), "iris-1200", 82)


def like(patch, height, width, seed):
    """Noise of any size with the same mix of fine and coarse structure as a piece of the photo, so it has no seams."""
    size = patch.shape[0]
    spectrum = np.abs(np.fft.fft2((patch - patch.mean()) * np.outer(np.hanning(size), np.hanning(size))))
    distance = np.hypot(*np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size)))
    steps = np.linspace(0, 0.5, 60)
    profile = [spectrum[(distance >= a) & (distance < b)].mean() for a, b in pairwise(steps)]
    wanted = np.hypot(*np.meshgrid(np.fft.fftfreq(width), np.fft.fftfreq(height)))
    noise = np.fft.fft2(np.random.default_rng(seed).standard_normal((height, width)))
    noise = np.real(np.fft.ifft2(noise * np.interp(wanted, (steps[:-1] + steps[1:]) / 2, profile)))
    return noise / noise.std()


def blurred(values, radius):
    fy, fx = np.fft.fftfreq(values.shape[0]), np.fft.fftfreq(values.shape[1])
    soft = np.exp(-2 * (np.pi * radius) ** 2 * (fx[None] ** 2 + fy[:, None] ** 2))
    return np.real(np.fft.ifft2(np.fft.fft2(values) * soft))


def wall(name, width, height, lamp, reach):
    photo = linear(Image.open(PUBLIC / "eye/iris-2048.webp").convert("RGB"))
    grey = photo.mean(axis=2)
    deepest = linear([58, 51, 29])
    x, y = grid(height, width)
    # Distances in half-heights, so the pool of light stays round.
    distance = np.hypot((x - lamp[0]) * width / height, y - lamp[1])
    pool = np.exp(-((distance / reach) ** 2))
    fibers = grey[260:772, 760:1272]
    coarse, fine = blurred(like(fibers, height, width, 1), 38), blurred(like(fibers, height, width, 2), 9)
    mottling = 0.65 * coarse / coarse.std() + 0.35 * fine / fine.std()
    light = deepest * np.array([1.24, 0.93, 0.60]) * (2.5 * pool * (1 + 0.06 * mottling))[..., None]
    edges = smooth(1.12, 0.30, np.hypot(x, 0.96 * y + 0.10))
    light = linear(DARK) + light * edges[..., None]
    grey = np.asarray(Image.open(PUBLIC / "eye/iris-2048.webp").convert("L"), dtype=float)
    grain = like(grey[1300:1428, 1500:1628], height, width, 3)
    channels = light ** (1 / 2.2) * 255 + 1.7 * grain[..., None]
    save(Image.fromarray(np.clip(channels, 0, 255).round().astype(np.uint8)), name, 90)


def retina():
    photo = Image.open(PUBLIC / "eye/fundus.webp").convert("RGB").crop((12, 10, 1398, 1396))
    x, y = grid(photo.height, photo.width)
    r = np.hypot(x, y)
    light = linear(photo)
    # A camera flash made this photo, so it is far brighter than one lamp in a dark room would leave it.
    lit = np.clip(0.62 - 0.44 * x - 0.24 * y, 0.05, None)
    light = 1.25 * light**1.25 * lit[..., None] * np.array([1.05, 0.98, 0.62])
    brown = light.mean(axis=2, keepdims=True) * np.array([1.75, 0.88, 0.45])
    light += 0.38 * (brown - light)
    light *= (1 - 0.45 * smooth(0.82, 1.0, r))[..., None]
    return picture(light, 1 - smooth(0.982, 0.997, r))


def scan(name, strength=1.25, solid=False):
    photo = Image.open(PUBLIC / name).convert("L")
    grey = np.asarray(photo, dtype=float) / 255
    x, _ = grid(*grey.shape)
    lit = strength * np.clip(1.0 - 0.42 * x, 0.2, None)
    light = (grey**2.2 * lit)[..., None] * np.array([1.14, 0.96, 0.68])
    if solid:
        return picture(light * np.array([1.12, 0.96, 0.70]) + linear([34, 28, 15]))
    down = np.linspace(0, 1, grey.shape[0])[:, None]
    fade = smooth(1.0, 0.95, np.abs(x)) * smooth(0.0, 0.05, down) * smooth(1.0, 0.72, down)
    return picture(light, smooth(0.07, 0.30, grey) * fade)


def close(image, name, width, blur, turn, muted=0.0, shade=1.0):
    """Out of focus and toned down, the way things right in front of a lens look."""
    image = image.convert("RGBA").resize((width, round(width * image.height / image.width)), Image.LANCZOS)
    margin = round(3 * blur)
    room = Image.new("RGBA", (image.width + 2 * margin, image.height + 2 * margin))
    room.paste(image, (margin, margin))
    pixels = np.asarray(room.rotate(turn, Image.BICUBIC, expand=True), dtype=float)
    color, alpha = pixels[..., :3], pixels[..., 3:] / 255
    grey = color.mean(axis=2, keepdims=True)
    color = (grey + (color - grey) * (1 - muted)) * shade * alpha
    color = np.dstack([blurred(color[..., i], blur) for i in range(3)])
    alpha = blurred(alpha[..., 0], blur)[..., None].clip(0, 1)
    color = color / np.maximum(alpha, 1e-3)
    save(Image.fromarray(np.dstack([color, 255 * alpha]).clip(0, 255).round().astype(np.uint8)), name, 78)


def main():
    iris()
    wall("wall-wide", 2400, 1500, (-0.52, -0.55), 1.22)
    wall("wall-tall", 1000, 1900, (-0.60, -0.62), 0.92)
    inside = retina()
    save(inside, "retina", 82)
    save(scan("eye/slice.webp", 2.1), "scan", 86)
    close(scan("scans/drusen-view.webp", 0.9, solid=True), "near-scan", 900, 15, 24)
    close(inside, "near-retina", 620, 8, 0, muted=0.12, shade=0.85)
    close(scan("scans/dme-view.webp", 0.8, solid=True), "near-slide", 700, 7, -17, shade=0.72)


if __name__ == "__main__":
    main()
