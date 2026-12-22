"""Add OCTDL, scanned on a second brand of device, to a Kermany manifest without splitting any patient.

The full-size OCTDL mirror has renamed files and no patient IDs. A cropped copy on Hugging Face kept the original
names, which start with the disease and the patient ID, so each scan is matched to that copy by picture content.

    python -m ml.data.merge_octdl --base artifacts/splits/kermany_41k/manifest.csv \
        --scans data/external/octdl_full/images --labels data/external/octdl_full/OCTDL_labels.csv \
        --named data/external/octdl_names --out artifacts/splits/kermany_octdl/manifest.csv
"""

from __future__ import annotations

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter
from sklearn.model_selection import StratifiedGroupKFold

from ml.data import OTHER_DISEASE

NAME = re.compile(r"^[A-Za-z]+_(\d+)_\d+$")
MIN_SIMILARITY = 0.90
MIN_LEAD = 0.02  # over the best scan of any other patient


def label_for(disease: str, condition: str) -> str | None:
    """The training label, or None where the diagnosis overlaps two classes and would only teach confusion."""
    exact = {("AMD", "drusen"): "DRUSEN", ("AMD", "MNV"): "CNV", ("DME", "ME"): "DME", ("NO", "NO"): "NORMAL"}
    ambiguous = {("AMD", "MNV_suspected"), ("RVO", "ME")}
    if (disease, condition) in ambiguous:
        return None
    return exact.get((disease, condition), OTHER_DISEASE)


def signature(path: Path, *, crop: bool) -> np.ndarray:
    """A small, locally normalised picture that survives the copy's denoising and contrast changes."""
    with Image.open(path) as image:
        grey = image.convert("L")
    if crop:
        side = min(grey.size)
        left, top = (grey.width - side) // 2, (grey.height - side) // 2
        grey = grey.crop((left, top, left + side, top + side))
    small = gaussian_filter(np.asarray(grey.resize((40, 40), Image.Resampling.BOX), np.float32), 0.7)
    mean = uniform_filter(small, 15)
    flat = ((small - mean) / (np.sqrt(uniform_filter((small - mean) ** 2, 15)) + 4)).ravel()
    flat -= flat.mean()
    return flat / (np.linalg.norm(flat) + 1e-6)


def find_patients(scans: list[Path], named: Path) -> list[str | None]:
    """The patient behind each scan. ``scans`` must be in file-number order; None means unknown."""
    copies = sorted(p for p in named.rglob("*.jpg") if NAME.match(p.stem))
    owners = np.array([NAME.match(p.stem).group(1) for p in copies])  # type: ignore[union-attr]
    with ThreadPoolExecutor(8) as pool:
        ours = np.stack(list(pool.map(lambda p: signature(p, crop=True), scans)))
        theirs = np.stack(list(pool.map(lambda p: signature(p, crop=False), copies)))
    patients: list[str | None] = []
    for row in ours @ theirs.T:
        owner = owners[row.argmax()]
        rival = row[owners != owner].max(initial=-1.0)
        patients.append(str(owner) if row.max() >= MIN_SIMILARITY and row.max() - rival >= MIN_LEAD else None)

    # Files are numbered patient by patient, so a gap inside one patient's run belongs to that patient.
    known = pd.Series(patients, dtype=object)
    before, after = known.ffill(), known.bfill()
    return [p or (b if b == a else None) for p, b, a in zip(patients, before, after, strict=True)]


def split_by_patient(frame: pd.DataFrame, seed: int) -> pd.Series:
    """About 55% train, 10% validation and 35% test, stratified by label, with every patient in exactly one."""
    folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    split = pd.Series("train", index=frame.index)
    for fold, (_, held_out) in enumerate(folds.split(frame, frame.label, groups=frame.patient_id)):
        if fold < 9:
            split.iloc[held_out] = "test" if fold < 7 else "val"
    return split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])  # type: ignore[union-attr]
    for name in ("base", "scans", "labels", "named", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--weight", type=float, default=8.0, help="how much more often to draw an OCTDL scan")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    files = {p.name: p for p in args.scans.rglob("*.jpg")}
    octdl = pd.read_csv(args.labels, index_col=0).fillna({"condition": "none"})
    octdl = octdl[octdl.file_name.isin(files)]
    parts = octdl.file_name.str.extract(r"^(.*?)(\d+)\.jpg$")
    octdl = octdl.assign(prefix=parts[0], number=parts[1].astype(int)).sort_values(["prefix", "number"])
    octdl["path"] = [str(files[name].resolve()) for name in octdl.file_name]
    octdl["patient_id"] = None
    for _, group in octdl.groupby("prefix"):
        octdl.loc[group.index, "patient_id"] = find_patients([Path(p) for p in group.path], args.named)
    print(f"patient found for {octdl.patient_id.notna().sum()} of {len(octdl)} OCTDL scans")

    octdl = octdl[octdl.patient_id.notna()].reset_index(drop=True)
    octdl["patient_id"] = "octdl_" + octdl.patient_id.astype(str)
    octdl["label"] = [label_for(d, c) for d, c in zip(octdl.disease, octdl.condition, strict=True)]
    octdl["split"] = split_by_patient(octdl.assign(label=octdl.disease + octdl.condition), args.seed)
    octdl["finding"] = octdl.disease + ":" + octdl.condition
    # Validation scores only classes the model can name; the test split keeps everything for the final check.
    unusable = octdl.label.isna() | ((octdl.split == "val") & (octdl.label == OTHER_DISEASE))
    octdl.loc[unusable & (octdl.split != "test"), "split"] = "unused"

    base = pd.read_csv(args.base).assign(source="kermany", weight=1.0)
    added = octdl[["path", "label", "patient_id", "split", "finding"]].assign(
        filename=octdl.file_name, source="octdl", weight=args.weight
    )
    merged = pd.concat([base, added], ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out, index=False)
    print(octdl.groupby(["finding", "split"]).size().unstack(fill_value=0).to_string())
    print(f"patients per split: {octdl.groupby('split').patient_id.nunique().to_dict()}")


if __name__ == "__main__":
    main()
