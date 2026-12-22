"""Score checkpoints on scans they have never seen, and write the numbers the website shows.

    python -m ml.report_card --checkpoint artifacts/<new>/best.pt --previous artifacts/<old>/best.pt \
        --manifest artifacts/splits/kermany_octdl/manifest.csv --manifest artifacts/splits/octid/manifest.csv \
        --out apps/web/src/data/results.json --out apps/api/app/data/results.json
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from ml.data import OTHER_DISEASE
from ml.data.dataset import IMAGENET_MEAN, IMAGENET_STD
from ml.data.preprocessing import preprocess_oct_pil
from ml.models.factory import RetinaClassifier
from ml.models.safety import MIN_CONFIDENCE

WHITE, BLACK, WINDOW = (255, 255, 255), (0, 0, 0), (40, 42, 48)
Change = Callable[[Image.Image], Image.Image]

UNCLEAR = "UNCLEAR"
# These diagnoses overlap an answer without matching it. "Wet AMD" may well be right for a scan labeled only
# "macular degeneration" or "suspected wet AMD", and so may "diabetic swelling" for "diabetic retinopathy".
OVERLAPPING = {"AMD:MNV_suspected", "AMD", "DR"}


def _compress(im: Image.Image) -> Image.Image:
    buffer = BytesIO()
    im.save(buffer, format="JPEG", quality=25)
    return Image.open(buffer).convert("RGB")


def _pad(im: Image.Image, left: float, top: float, right: float, bottom: float, fill: tuple[int, ...]) -> Image.Image:
    w, h = im.size
    return ImageOps.expand(im, (int(w * left), int(h * top), int(w * right), int(h * bottom)), fill=fill)


def _enhance(im: Image.Image) -> Image.Image:
    calm = im.convert("L").filter(ImageFilter.MedianFilter(7)).filter(ImageFilter.GaussianBlur(1))
    return ImageOps.autocontrast(calm.filter(ImageFilter.UnsharpMask(40, 110, 0)), cutoff=(0, 0.3)).convert("RGB")


def _beside_retina_photo(im: Image.Image) -> Image.Image:
    size = im.height
    y, x = np.mgrid[0:size, 0:size]
    radius = np.hypot(x - size / 2, y - size / 2) / (size / 2)
    photo = np.clip(150 - 60 * radius, 0, 255) * (radius < 1) + np.random.default_rng(1).normal(0, 8, (size, size))
    photo[((x - size * 0.72) ** 2 + (y - size * 0.48) ** 2) < (size * 0.08) ** 2] = 225
    canvas = Image.new("RGB", (size + im.width, size))
    canvas.paste(Image.fromarray(np.clip(photo, 0, 255).astype(np.uint8)), (0, 0))
    canvas.paste(im, (size, 0))
    return canvas


def _annotate(im: Image.Image) -> Image.Image:
    marked = im.copy()
    draw = ImageDraw.Draw(marked)
    w, h = marked.size
    draw.text((8, 8), "OD  Macula  HRA+OCT  Q:32dB", fill=WHITE)
    draw.line((w * 0.5, h * 0.86, w * 0.48, h * 0.7), fill=(255, 255, 0), width=3)
    draw.rectangle((w * 0.86, h * 0.9, w * 0.97, h * 0.91), fill=WHITE)
    return marked


def _app_window(im: Image.Image) -> Image.Image:
    """A viewer: title and tools on top, status line below, flat gray around the scan."""
    w, h = im.size
    side, bar = w // 12, max(26, h // 11)
    window = Image.new("RGB", (w + 2 * side, h + 4 * bar), WINDOW)
    draw = ImageDraw.Draw(window)
    font = ImageFont.load_default(bar * 0.36)
    draw.rectangle((0, 0, window.width, bar), fill=(24, 25, 29))
    draw.text((window.width / 2, bar / 2), "Macula, right eye", fill=(235, 235, 235), font=font, anchor="mm")
    x = side
    for tool in ("Open", "Measure", "Contrast", "Export"):
        width = draw.textlength(tool, font=font) + bar * 0.7
        draw.rounded_rectangle((x, bar * 1.35, x + width, bar * 2.05), bar * 0.14, fill=(66, 70, 80))
        draw.text((x + width / 2, bar * 1.7), tool, fill=(225, 225, 225), font=font, anchor="mm")
        x += width + bar * 0.25
    status = "Slice 13 of 25      Zoom 100%      Signal 28 dB"
    draw.text((side, window.height - bar * 0.75), status, fill=(185, 188, 196), font=font, anchor="lm")
    window.paste(im, (side, round(2.5 * bar)))
    return window


def _resize(im: Image.Image, width: float, height: float) -> Image.Image:
    return im.resize((max(48, int(im.width * width)), max(48, int(im.height * height))), Image.Resampling.BILINEAR)


UPLOADS: dict[str, Change] = {
    "As exported": lambda im: im,
    "Heavily compressed": _compress,
    "Squashed into a square": lambda im: im.resize((224, 224), Image.Resampling.BILINEAR),
    "Shrunk to 40%": lambda im: _resize(im, 0.4, 0.4),
    "Speckle removed": lambda im: im.filter(ImageFilter.MedianFilter(5)),
    "Smoothed and sharpened": _enhance,
    "On a white page": lambda im: _pad(im, 0.12, 0.12, 0.12, 0.12, WHITE),
    "Phone screenshot": lambda im: _pad(im, 0, 0.6, 0, 0.6, BLACK),
    "Inside an app window": _app_window,
    "Next to a retina photo": _beside_retina_photo,
    "Labels and an arrow": _annotate,
    "Black and white swapped": ImageOps.invert,
    "Too dark": lambda im: im.point(lambda v: int(255 * (v / 255) ** 1.7)),
    "Too bright": lambda im: im.point(lambda v: int(255 * (v / 255) ** 0.6)),
    "Zoomed in": lambda im: im.crop((int(im.width * 0.2), 0, int(im.width * 0.8), im.height)),
    "Flattened to half height": lambda im: _resize(im, 1, 0.5),
}


def marking_labels(rows: pd.DataFrame) -> pd.Series:
    """What each answer is marked against: one of the classes, another disease, or a label too unclear to mark."""
    return rows.label.fillna(OTHER_DISEASE).mask(rows.finding.isin(OVERLAPPING), UNCLEAR)


def summarise(probs: np.ndarray, unsure: np.ndarray, labels: list[str], classes: list[str]) -> dict[str, Any]:
    """Count what a visitor would have been told: a row per true label, a column per answer, "not sure" last.

    Below the classes come two more rows: diseases the model has no name for, where only "not sure" is right, and
    unclear labels, which nobody can mark.
    """
    row_of = {label: i for i, label in enumerate([*classes, OTHER_DISEASE, UNCLEAR])}
    truth = np.array([row_of.get(label, len(classes)) for label in labels])
    guess = probs.argmax(axis=1)
    told = np.where(unsure, len(classes), guess)
    counts = np.zeros((len(row_of), len(classes) + 1), dtype=int)
    np.add.at(counts, (truth, told), 1)
    return {"scans": len(labels), "first_guess_right": int((guess == truth).sum()), "answers": counts.tolist()}


def missed(rows: pd.DataFrame, probs: np.ndarray, unsure: np.ndarray, classes: list[str]) -> list[dict[str, Any]]:
    """Sick scans that a visitor would have been told are normal."""
    wrong = (probs.argmax(axis=1) == classes.index("NORMAL")) & ~unsure & (rows.label != "NORMAL").to_numpy()
    return [
        {
            "source": row.source,
            "file": row.filename,
            "truth": row.label if row.label in classes else row.finding,
            "confidence": round(float(confidence), 4),
        }
        for row, confidence in zip(rows[wrong].itertuples(), probs[wrong].max(axis=1), strict=True)
    ]


def old_warning(logits: np.ndarray, state: dict[str, float], temperature: float) -> np.ndarray:
    """The energy and entropy limits that earlier releases used to mark a scan as unusual."""
    scaled = logits / temperature
    log_total = np.logaddexp.reduce(scaled, axis=1, keepdims=True)
    log_probs = scaled - log_total
    entropy = -(np.exp(log_probs) * log_probs).sum(axis=1)
    return (-temperature * log_total[:, 0] > state["energy_threshold"]) | (entropy > state["entropy_threshold"])


class Reader:
    """A checkpoint, read exactly as the API reads its ONNX copy: averaged over the scan and its mirror."""

    def __init__(self, checkpoint: Path, device: torch.device) -> None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.classes: list[str] = saved["classes"]
        self.size = (int(saved["input_height"]), int(saved["input_width"]))
        self.temperature = float(saved["temperature"])
        self.old_limits: dict[str, float] = saved["ood_state"]
        self.id = str(saved["config"]["experiment_name"])
        self.model = RetinaClassifier.from_checkpoint(saved).to(device)

    def __call__(self, batch: torch.Tensor) -> np.ndarray:
        with torch.no_grad(), torch.autocast(batch.device.type, dtype=torch.float16, enabled=batch.is_cuda):
            logits = 0.5 * (self.model(batch) + self.model(batch.flip(3)))
        return logits.float().cpu().numpy()

    def probabilities(self, logits: np.ndarray) -> np.ndarray:
        return torch.from_numpy(logits / self.temperature).softmax(dim=-1).numpy()


def batches(jobs: list[tuple[str, Change]], size: tuple[int, int], device: torch.device) -> Iterator[torch.Tensor]:
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def load(job: tuple[str, Change]) -> np.ndarray:
        path, change = job
        with Image.open(path) as image:
            return np.asarray(preprocess_oct_pil(change(image.convert("RGB")), size))

    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(jobs), 32):
            pixels = torch.from_numpy(np.stack(list(pool.map(load, jobs[start : start + 32]))))
            yield (pixels.to(device).permute(0, 3, 1, 2).float() / 255.0 - mean) / std


def score(readers: dict[str, Reader], jobs: list[tuple[str, Change]], device: torch.device) -> dict[str, np.ndarray]:
    out: dict[str, list[np.ndarray]] = {name: [] for name in readers}
    for batch in batches(jobs, next(iter(readers.values())).size, device):
        for name, reader in readers.items():
            out[name].append(reader(batch))
    return {name: np.concatenate(parts) for name, parts in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])  # type: ignore[union-attr]
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, action="append", required=True)
    args = parser.parse_args()

    started = time.time()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    readers = {"current": Reader(args.checkpoint, device), "previous": Reader(args.previous, device)}
    classes = readers["current"].classes
    rows = pd.concat([pd.read_csv(path, low_memory=False) for path in args.manifest], ignore_index=True)
    rows = rows[rows.split == "test"].reset_index(drop=True)
    rows["label"] = marking_labels(rows)
    unchanged = UPLOADS["As exported"]
    logits = score(readers, [(path, unchanged) for path in rows.path], device)

    def cards(answers: dict[str, np.ndarray], labels: pd.Series) -> dict[str, Any]:
        new, old = readers["current"], readers["previous"]
        probs = new.probabilities(answers["current"])
        warned = old_warning(answers["previous"], old.old_limits, old.temperature)
        return {
            "current": summarise(probs, probs.max(axis=1) < MIN_CONFIDENCE, labels.tolist(), classes),
            "previous": summarise(old.probabilities(answers["previous"]), warned, labels.tolist(), classes),
        }

    def pick(mask: pd.Series) -> dict[str, Any]:
        return cards({name: values[mask.to_numpy()] for name, values in logits.items()}, rows.label[mask])

    tests = [
        {"id": source, "patients": int(group.patient_id.nunique()) or None, **pick(rows.source == source)}
        for source, group in rows.groupby("source", sort=False)
    ]
    probs = readers["current"].probabilities(logits["current"])
    misses = missed(rows, probs, probs.max(axis=1) < MIN_CONFIDENCE, classes)
    findings = {
        f"{source}:{finding}": pick((rows.source == source) & (rows.finding == finding))["current"]
        for source, finding in rows[["source", "finding"]].dropna().drop_duplicates().itertuples(index=False)
    }

    main_test = rows[rows.source == rows.source.iloc[0]]
    drusen = main_test[main_test.label == "DRUSEN"].sample(220, random_state=1)
    healthy = main_test[main_test.label == "NORMAL"].sample(110, random_state=1)
    sample = pd.concat([drusen, healthy])
    changed = score(readers, [(path, change) for change in UPLOADS.values() for path in sample.path], device)
    uploads = []
    for i, name in enumerate(UPLOADS):
        part = slice(i * len(sample), (i + 1) * len(sample))
        uploads.append({"name": name, **cards({k: v[part] for k, v in changed.items()}, sample.label)})

    report = {
        "min_confidence": MIN_CONFIDENCE,
        "classes": classes,
        "models": {name: reader.id for name, reader in readers.items()},
        "tests": tests,
        "missed": misses,
        "findings": findings,
        "uploads": uploads,
    }
    for path in args.out:
        path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(rows)} scans and {len(uploads) * len(sample)} altered copies in {time.time() - started:.0f}s")
    for test in tests:
        print(test["id"], json.dumps(test))


if __name__ == "__main__":
    main()
