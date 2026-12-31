"""Surface pictures for ``ml/site_eye.py``: the photos the site already shows, and vessels grown to match them.

Every picture looks straight at one end of the eye. The distance from the middle stands for the distance along the
surface, so shapes keep their size near the middle and stretch only a little toward the edge.
"""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

PUBLIC = Path(__file__).parents[1] / "apps/web/public"
SIZE = 3072


def smooth(low, high, x):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def cloud(rng, scale, size=SIZE):
    """Soft random patches, about ``scale`` pixels wide, from -1 to 1."""
    small = max(4, round(3 * size / scale))
    noise = ndimage.zoom(
        ndimage.gaussian_filter(rng.standard_normal((small, small)), 1, mode="wrap"), size / small, order=3
    )
    return np.clip(noise[:size, :size] / (2.2 * noise.std()), -1, 1)


class Ink:
    """A sheet that collects vessels. Each keeps the darkest value anywhere, so crossings don't add up."""

    def __init__(self, size=SIZE):
        self.sheet = np.zeros((size, size), np.float32)

    def dab(self, x, y, width, strength=1.0):
        reach = int(np.ceil(1.6 * width + 1.5))
        left, top = int(x) - reach, int(y) - reach
        size = self.sheet.shape[0]
        if left < 0 or top < 0 or left + 2 * reach >= size or top + 2 * reach >= size:
            return
        yy, xx = np.mgrid[top : top + 2 * reach + 1, left : left + 2 * reach + 1]
        inside = np.clip(width / 2 + 0.75 - np.hypot(xx - x, yy - y), 0, 1.5) / 1.5
        part = self.sheet[top : top + 2 * reach + 1, left : left + 2 * reach + 1]
        np.maximum(part, inside * strength, out=part)


def grow(
    ink, rng, start, heading, width, length, *, wander, curl, fork, thinnest=1.0, pull=None, hold=0.003, strength=1.0
):
    """One vessel and all its branches. ``pull`` bends the heading at a place, so that vessels follow the eye."""
    x, y = start
    # Two waves that never fall into step, so that no bend repeats.
    swing, phase, other = curl * rng.uniform(0.6, 1.4), rng.uniform(0, 6.28), rng.uniform(0.31, 0.47)
    step, gone = max(0.8, 0.3 * width), 0.0
    since = 0.0
    while gone < length and width > thinnest:
        if pull is not None:
            wanted = pull(x, y)
            heading += hold * step * np.arctan2(np.sin(wanted - heading), np.cos(wanted - heading))
        heading += wander * np.sqrt(step) * rng.standard_normal()
        wave = gone / (6 * width + 14)
        lean = heading + swing * (0.6 * np.sin(phase + wave) + 0.7 * np.sin(2.3 * phase + other * wave))
        x, y = x + step * np.cos(lean), y + step * np.sin(lean)
        ink.dab(x, y, width, strength)
        gone, since = gone + step, since + step
        width *= 1 - 0.00028 * step
        if since > fork * rng.uniform(0.6, 1.6):
            since = 0.0
            side = rng.choice([-1, 1])
            share = rng.uniform(0.45, 0.8)
            turn, left = heading + side * rng.uniform(0.4, 1.15), (length - gone) * rng.uniform(0.4, 0.95)
            same = {
                "wander": wander,
                "curl": curl,
                "thinnest": thinnest,
                "pull": pull,
                "hold": hold,
                "strength": strength,
            }
            grow(ink, rng, (x, y), turn, width * share, left, fork=fork * 0.8, **same)
            width *= (1 - 0.55 * share**2) ** 0.5


def save(color, path):
    Image.fromarray((np.clip(color, 0, 1) * 255).round().astype(np.uint8)).save(path)


def retina(path, photo_reach):
    """The fundus photo in the middle, and past its edge the same vessels carried on to the rim of the bowl."""
    rng = np.random.default_rng(7)
    photo = Image.open(PUBLIC / "eye/fundus.webp").convert("RGB").crop((12, 10, 1398, 1396))
    across = round(SIZE * photo_reach)
    photo = np.asarray(photo.resize((across, across), Image.LANCZOS), dtype=np.float64) / 255
    middle, radius = SIZE / 2, across / 2
    y, x = np.mgrid[0:SIZE, 0:SIZE] - middle
    r, angle = np.hypot(x, y), np.arctan2(y, x)

    # The ground beyond the photo: its outer part without vessels, mirrored at the edge.
    soft = ndimage.median_filter(photo[::8, ::8], size=(23, 23, 1))
    soft = np.dstack([ndimage.gaussian_filter(soft[..., i], 7) for i in range(3)])
    mirror = np.clip(np.where(r < 0.9 * radius, r, 1.72 * radius - 0.9 * r), 0.35 * radius, 0.88 * radius)
    at = np.array([mirror * np.sin(angle), mirror * np.cos(angle)]) + radius
    ground = np.dstack([ndimage.map_coordinates(soft[..., i], at / 8, order=1, mode="nearest") for i in range(3)])
    ground = np.dstack([ndimage.gaussian_filter(ground[..., i], 26) for i in range(3)])
    band = (r > 0.90 * radius) & (r < 0.96 * radius)
    pasted = np.zeros_like(ground)
    corner = round(middle - radius)
    pasted[corner : corner + across, corner : corner + across] = photo
    ground *= pasted[band].mean(axis=0) / ground[band].mean(axis=0)
    ground *= (1 + 0.05 * cloud(rng, 260) + 0.03 * cloud(rng, 60))[..., None]
    ground *= (1 - 0.30 * smooth(radius, middle, r))[..., None]

    # Where vessels leave the photo, and how wide they are there.
    turn = np.linspace(-np.pi, np.pi, 3600, endpoint=False)
    ring = 0.93 * radius
    green = ndimage.map_coordinates(
        photo[..., 1], [ring * np.sin(turn) + radius, ring * np.cos(turn) + radius], order=1
    )
    dip = ndimage.gaussian_filter1d(green, 60, mode="wrap") - ndimage.gaussian_filter1d(green, 2.5, mode="wrap")
    marks, count = ndimage.label(dip > 0.016)
    ink = Ink()
    outward = lambda px, py: np.arctan2(py - middle, px - middle)  # noqa: E731
    for i in range(1, count + 1):
        spot = np.flatnonzero(marks == i)
        width = np.clip(0.8 * len(spot) * ring * (turn[1] - turn[0]), 4, 17)
        a = turn[spot[np.argmax(dip[spot])]]
        begin = (middle + 0.93 * radius * np.cos(a), middle + 0.93 * radius * np.sin(a))
        grow(
            ink,
            rng,
            begin,
            a + rng.uniform(-0.25, 0.25),
            width,
            1.1 * (middle - radius),
            wander=0.012,
            curl=0.22,
            fork=230,
            thinnest=2.0,
            pull=outward,
            hold=0.0016,
        )
    for a in rng.uniform(-np.pi, np.pi, 18):
        begin = (middle + radius * np.cos(a), middle + radius * np.sin(a))
        grow(
            ink,
            rng,
            begin,
            a,
            rng.uniform(4, 9),
            middle - radius,
            wander=0.014,
            curl=0.26,
            fork=210,
            thinnest=2.0,
            pull=outward,
            hold=0.0016,
        )
    vessels = ndimage.gaussian_filter(ink.sheet, 0.8)[..., None]
    outside = ground * (1 - vessels * np.array([0.12, 0.30, 0.24]))

    keep = smooth(0.965 * radius, 0.90 * radius, r)[..., None]
    save(outside * (1 - keep) + pasted * keep, path)


def white(path, limbus, insertions):
    """The front of the sclera under its clear skin: ivory, a little blue, with fine winding vessels."""
    rng = np.random.default_rng(11)
    middle = SIZE / 2
    y, x = np.mgrid[0:SIZE, 0:SIZE] - middle
    r = np.hypot(x, y) / middle
    fine, deep = Ink(), Ink()
    inward = lambda px, py: np.arctan2(middle - py, middle - px)  # noqa: E731
    for _ in range(120):
        a, far = rng.uniform(-np.pi, np.pi), rng.uniform(0.62, 0.97)
        begin = (middle * (1 + far * np.cos(a)), middle * (1 + far * np.sin(a)))
        length = (far - limbus) * middle * rng.uniform(0.5, 1.08)
        grow(
            fine,
            rng,
            begin,
            a + np.pi + rng.uniform(-0.6, 0.6),
            rng.uniform(2.4, 6.5),
            length,
            wander=0.036,
            curl=0.50,
            fork=170,
            thinnest=1.3,
            pull=inward,
            hold=0.0024,
            strength=rng.uniform(0.25, 0.95),
        )
    for a in insertions:
        for spread in (-0.13, 0.10):
            begin = (middle * (1 + 0.80 * np.cos(a + spread)), middle * (1 + 0.80 * np.sin(a + spread)))
            grow(
                deep,
                rng,
                begin,
                a + np.pi,
                10,
                (0.80 - limbus) * middle,
                wander=0.030,
                curl=0.55,
                fork=210,
                thinnest=1.6,
                pull=inward,
                hold=0.0028,
            )
    base = np.array([0.90, 0.865, 0.80]) * (1 + 0.035 * cloud(rng, 420) + 0.02 * cloud(rng, 90))[..., None]
    base += np.array([-0.05, -0.02, 0.03]) * (0.5 + 0.5 * cloud(rng, 600))[..., None] * 0.6
    # Pinker toward the folds of the lids, and a grey seam where the white turns into the clear cornea.
    base *= 1 - smooth(0.55, 1.0, r)[..., None] * np.array([0.03, 0.15, 0.16])
    seam = np.exp(-(((r - limbus) / 0.030) ** 2))[..., None]
    base = base * (1 - 0.42 * seam) + 0.42 * seam * np.array([0.47, 0.45, 0.40])
    blush = ndimage.gaussian_filter(fine.sheet, 22)[..., None]
    base *= 1 - 0.55 * blush * np.array([0.05, 0.75, 0.75])
    base *= 1 - ndimage.gaussian_filter(deep.sheet, 1.6)[..., None] * np.array([0.34, 0.66, 0.60])
    base *= 1 - 0.85 * ndimage.gaussian_filter(fine.sheet, 0.7)[..., None] * np.array([0.22, 0.78, 0.76])
    save(base, path)


def back(path, nerve):
    """The back of the sclera: matte cream fibers, with small vessels going in around the optic nerve."""
    rng = np.random.default_rng(13)
    middle = SIZE / 2
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    weave = ndimage.gaussian_filter(rng.standard_normal((SIZE, SIZE)), (1, 16)) + ndimage.gaussian_filter(
        rng.standard_normal((SIZE, SIZE)), (16, 1)
    )
    weave /= 3 * weave.std()
    base = (
        np.array([0.86, 0.79, 0.69]) * (1 + 0.05 * cloud(rng, 380) + 0.03 * cloud(rng, 70) + 0.022 * weave)[..., None]
    )
    ink = Ink()
    cx, cy = middle * (1 + nerve[0]), middle * (1 + nerve[1])
    for a in np.linspace(0, 2 * np.pi, 15)[:-1] + rng.uniform(-0.15, 0.15, 14):
        near = rng.uniform(0.17, 0.24) * middle
        grow(
            ink,
            rng,
            (cx + near * np.cos(a), cy + near * np.sin(a)),
            a,
            rng.uniform(6, 13),
            rng.uniform(0.2, 0.8) * middle,
            wander=0.022,
            curl=0.5,
            fork=260,
            thinnest=1.8,
        )
    base *= 1 - ndimage.gaussian_filter(ink.sheet, 1.4)[..., None] * np.array([0.26, 0.55, 0.50])
    near = np.hypot(x - cx, y - cy) / middle
    base *= 1 - 0.18 * np.exp(-((near / 0.22) ** 2))[..., None] * np.array([0.4, 1, 1])
    save(base, path)


def velvet(path, color, seed, grain, vessels=0):
    """An even layer with a fine grain, for the pigment layer and the inside of the choroid."""
    rng = np.random.default_rng(seed)
    base = np.array(color) * (1 + 0.16 * cloud(rng, 300) + 0.10 * cloud(rng, 40))[..., None]
    base *= (1 + grain * ndimage.gaussian_filter(rng.standard_normal((SIZE, SIZE)), 1.1) * 2.2)[..., None]
    if vessels:
        ink = Ink()
        for _ in range(vessels):
            grow(
                ink,
                rng,
                rng.uniform(0.06, 0.94, 2) * SIZE,
                rng.uniform(-np.pi, np.pi),
                rng.uniform(9, 26),
                rng.uniform(300, 900),
                wander=0.030,
                curl=0.35,
                fork=120,
                thinnest=4,
                strength=rng.uniform(0.3, 1),
            )
        base = base * (1 + 0.70 * ndimage.gaussian_filter(ink.sheet, 3.0)[..., None] * np.array([0.95, 0.75, 0.65]))
    save(base, path)
