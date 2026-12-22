"""Label original OCTID scans (a third scanner brand) by matching them to a processed copy that is sorted by disease.

The mirror with full-size originals has no labels; the labelled mirror has 224-pixel, smoothed crops. OCTID is only
ever used as a test, so every row goes to the test split.

    python -m ml.data.label_octid --originals data/external/octid --processed data/external/octid_labeled/images \
        --out artifacts/splits/octid/manifest.csv
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ml.data import OTHER_DISEASE
from ml.data.merge_octdl import MIN_LEAD, MIN_SIMILARITY, signature


def label_originals(originals: Path, processed: Path) -> pd.DataFrame:
    scans = sorted(originals.glob("*.jpg"))
    copies = sorted(processed.rglob("*.jpeg"))
    folders = np.array([copy.parent.name for copy in copies])
    with ThreadPoolExecutor(8) as pool:
        ours = np.stack(list(pool.map(lambda p: signature(p, crop=True), scans)))
        theirs = np.stack(list(pool.map(lambda p: signature(p, crop=False), copies)))
    rows = []
    for scan, row in zip(scans, ours @ theirs.T, strict=True):
        finding = folders[row.argmax()]
        rival = row[folders != finding].max(initial=-1.0)
        if row.max() < MIN_SIMILARITY or row.max() - rival < MIN_LEAD:
            continue
        # OCTID's other folders overlap the model's classes without matching them, so none has one right answer.
        label = "NORMAL" if finding == "Normal" else OTHER_DISEASE
        rows.append((str(scan.resolve()), scan.name, label, None, "test", "octid", finding))  # it names no patients
    return pd.DataFrame(rows, columns=["path", "filename", "label", "patient_id", "split", "source", "finding"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])  # type: ignore[union-attr]
    for name in ("originals", "processed", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    rows = label_originals(args.originals, args.processed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out, index=False)
    print(f"{len(rows)} originals labelled: {rows.finding.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
