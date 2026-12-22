"""Draw every unseen scan the website may show as one wall of tiles, and record what the model said about each.

Run ``ml.report_card`` first. This reads the same scans again and stops if the answers don't add up to the same counts.

    python -m ml.scan_wall --checkpoint artifacts/<name>/best.pt --manifest artifacts/splits/kermany_octdl/manifest.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from ml.data import OTHER_DISEASE
from ml.data.dataset import IMAGENET_MEAN, IMAGENET_STD
from ml.models.safety import MIN_CONFIDENCE
from ml.report_card import UNCLEAR, UPLOADS, Reader, batches, marking_labels, summarise
from ml.site_scans import SHOWABLE

ORDER = ["NORMAL", "DRUSEN", "DME", "CNV", OTHER_DISEASE, UNCLEAR]
TILE = (64, 128)  # the model's own 256 x 512 view of a scan, four times smaller
STRIP = 7  # rows of tiles per close-up file, so that looking at one scan does not download them all
# How a tile stands out from the ones that are right: the light it gains, and the share it keeps, per color channel.
LOOKS = {
    "unsure": ((0, 0, 0), (0.3, 0.3, 0.3)),
    "wrong": ((90, 12, 10), (0.65, 0.2, 0.17)),
    "unclear": ((0, 28, 32), (0.45, 0.85, 0.88)),
}


def arrange(rows: pd.DataFrame) -> pd.DataFrame:
    """Group the scans by what they show, in a fixed random order within each group."""
    shuffled = rows.sample(frac=1, random_state=1)
    group = shuffled.label.map(ORDER.index)
    return shuffled.iloc[np.argsort(group.to_numpy(), kind="stable")].reset_index(drop=True)


def columns_for(scans: int) -> int:
    """Tiles are twice as wide as tall, so this many columns make the wall about four times wider than tall."""
    return int((2 * scans) ** 0.5)


def paint(tiles: np.ndarray, looks: np.ndarray, columns: int) -> Image.Image:
    count, height, width = tiles.shape
    rows = -(-count // columns)
    wall = np.zeros((rows * columns, height, width, 3), dtype=np.uint8)
    wall[:count] = tiles[..., None]
    for look, (added, kept) in LOOKS.items():
        chosen = looks == look
        wall[:count][chosen] = np.round(np.clip(np.array(added) + tiles[chosen][..., None] * np.array(kept), 0, 255))
    return Image.fromarray(wall.reshape(rows, columns, height, width, 3).swapaxes(1, 2).reshape(rows * height, -1, 3))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])  # type: ignore[union-attr]
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--web", type=Path, default=Path("apps/web"))
    args = parser.parse_args()

    rows = pd.read_csv(args.manifest, low_memory=False)
    rows = rows[(rows.split == "test") & rows.source.isin(SHOWABLE)]
    wall = arrange(rows.assign(label=marking_labels(rows)))

    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reader = Reader(args.checkpoint, device)
    logits, pooled = [], []
    for batch in batches([(path, UPLOADS["As exported"]) for path in wall.path], reader.size, device):
        logits.append(reader(batch))
        gray = batch[:, :1] * IMAGENET_STD[0] + IMAGENET_MEAN[0]
        pooled.append(torch.nn.functional.adaptive_avg_pool2d(gray, TILE)[:, 0].cpu().numpy())
    probs = reader.probabilities(np.concatenate(logits))
    sure = probs.max(axis=1)
    unsure = sure < MIN_CONFIDENCE

    tests = json.loads((args.web / "src/data/results.json").read_text(encoding="utf-8"))["tests"]
    for source, group in wall.groupby("source"):
        counts = summarise(probs[group.index], unsure[group.index], group.label.tolist(), reader.classes)
        if counts != next(test["current"] for test in tests if test["id"] == source):
            raise SystemExit(f"The {source} answers differ from results.json. Run ml.report_card first.")

    # Every scanner exposes differently. Stretch each tile to its own brightest layer so the wall reads evenly.
    tiles = np.concatenate(pooled)
    tiles = np.clip(tiles / np.percentile(tiles, 99.5, axis=(1, 2), keepdims=True), 0, 1) ** 0.8
    tiles = np.round(tiles * 255).astype(np.uint8)
    said = np.where(unsure, len(reader.classes), probs.argmax(axis=1))
    right = np.array([*reader.classes, "unsure"])[said] == wall.label.to_numpy()
    looks = np.select([unsure, right, wall.label == UNCLEAR], ["unsure", "right", "unclear"], "wrong")
    columns = columns_for(len(wall))

    scans = args.web / "public" / "scans"
    for i, start in enumerate(range(0, len(wall), STRIP * columns)):
        part = slice(start, start + STRIP * columns)
        plain = np.full(len(tiles[part]), "right")
        paint(tiles[part], plain, columns).save(scans / f"wall-{i}.webp", quality=45, method=6)
    small = paint(tiles, looks, columns)
    small = small.resize((small.width // 4, small.height // 4), Image.Resampling.LANCZOS)
    small.save(scans / "wall.webp", quality=55, method=6)
    report = {
        "columns": columns,
        "strip": STRIP,
        "groups": [[label, int((wall.label == label).sum())] for label in ORDER],
        "findings": wall.finding[wall.label.isin([OTHER_DISEASE, UNCLEAR])].tolist(),
        "said": "".join(map(str, said)),
        "sure": "".join(f"{min(99, int(100 * share)):02d}" for share in sure),
    }
    (args.web / "src/data/wall.json").write_text(json.dumps(report) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(wall)} scans in {columns} columns, {small.width} x {small.height} pixels")


if __name__ == "__main__":
    main()
