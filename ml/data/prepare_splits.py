"""Patient-disjoint split preparation with exact and near-duplicate checks.

Supports:
- Kermany OCT2017 (filename pattern: CLASS-PATIENTID-IMG.jpeg)
- OCTID / OCTDL (directory-per-class with optional metadata CSV specifying patient_id)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
KERMANY_RE = re.compile(r"^[A-Za-z]+-(\d+)-\d+", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash_image(path: Path, hash_size: int = 8) -> str:
    """Compute perceptual difference hash (dHash) to catch near-duplicate B-scans."""
    with Image.open(path) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
        arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def extract_patient_id(path: Path, dataset_format: str) -> str:
    if dataset_format == "kermany":
        match = KERMANY_RE.match(path.stem)
        if match:
            return f"kermany_{match.group(1)}"
    return f"file_{path.stem}"


def scan_dataset(
    root: Path,
    dataset_format: str,
    metadata_csv: Path | None = None,
    compute_dhash: bool = True,
) -> pd.DataFrame:
    meta_map: dict[str, str] = {}
    if metadata_csv and metadata_csv.exists():
        meta_df = pd.read_csv(metadata_csv)
        if {"filename", "patient_id"}.issubset(meta_df.columns):
            meta_map = dict(zip(meta_df["filename"].astype(str), meta_df["patient_id"].astype(str), strict=True))

    rows: list[dict[str, Any]] = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        label = class_dir.name.upper()
        for img_path in sorted(class_dir.rglob("*")):
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            pid = meta_map.get(img_path.name) or extract_patient_id(img_path, dataset_format)
            row = {
                "path": str(img_path.resolve()),
                "filename": img_path.name,
                "label": label,
                "patient_id": pid,
                "sha256": sha256_file(img_path),
                "dhash": dhash_image(img_path) if compute_dhash else "",
            }
            rows.append(row)

    if not rows:
        raise ValueError(f"No valid OCT images found under {root}")
    return pd.DataFrame(rows)


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    before = len(df)
    df = df.drop_duplicates(subset=["sha256"]).reset_index(drop=True)
    exact_removed = before - len(df)

    near_removed = 0
    if "dhash" in df.columns and df["dhash"].astype(bool).any():
        before_d = len(df)
        df = df.drop_duplicates(subset=["dhash", "label"]).reset_index(drop=True)
        near_removed = before_d - len(df)

    return df, {"exact_duplicates_removed": exact_removed, "near_duplicates_removed": near_removed}


def assign_patient_splits(
    df: pd.DataFrame,
    seed: int = 42,
    n_splits: int = 10,
) -> pd.DataFrame:
    """Assign 80/10/10 patient-disjoint splits using StratifiedGroupKFold."""
    df = df.copy()
    groups = df["patient_id"].astype(str).values
    unique_groups = len(set(groups))
    effective_splits = min(n_splits, max(3, unique_groups))

    sgkf = StratifiedGroupKFold(n_splits=effective_splits, shuffle=True, random_state=seed)
    folds = np.full(len(df), -1, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["label"], groups)):
        folds[val_idx] = fold_idx

    df["fold"] = folds
    df["split"] = "train"
    df.loc[df["fold"] == 0, "split"] = "test"
    df.loc[df["fold"] == 1, "split"] = "val"
    return df


def verify_zero_leakage(df: pd.DataFrame) -> dict[str, Any]:
    split_patients = {
        s: set(df.loc[df["split"] == s, "patient_id"].astype(str))
        for s in ("train", "val", "test")
    }
    split_hashes = {
        s: set(df.loc[df["split"] == s, "sha256"].astype(str))
        for s in ("train", "val", "test")
    }
    overlaps = {
        "patient_train_val": len(split_patients["train"] & split_patients["val"]),
        "patient_train_test": len(split_patients["train"] & split_patients["test"]),
        "patient_val_test": len(split_patients["val"] & split_patients["test"]),
        "sha_train_val": len(split_hashes["train"] & split_hashes["val"]),
        "sha_train_test": len(split_hashes["train"] & split_hashes["test"]),
        "sha_val_test": len(split_hashes["val"] & split_hashes["test"]),
    }
    if any(v > 0 for v in overlaps.values()):
        raise RuntimeError(f"Data leakage detected across splits: {overlaps}")
    return {
        "leakage_free": True,
        "overlaps": overlaps,
        "counts_by_split": {
            s: dict(Counter(df.loc[df["split"] == s, "label"]))
            for s in ("train", "val", "test")
        },
        "patients_by_split": {s: len(v) for s, v in split_patients.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare patient-disjoint OCT dataset manifest.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--format", choices=["kermany", "octid", "octdl", "generic"], default="kermany")
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/splits"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-dhash", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = scan_dataset(args.data_root, args.format, args.metadata_csv, not args.no_dhash)
    df, dedup_stats = deduplicate(df)
    df = assign_patient_splits(df, seed=args.seed)
    audit = verify_zero_leakage(df)
    audit["dedup"] = dedup_stats
    audit["total_images"] = len(df)
    audit["seed"] = args.seed
    audit["format"] = args.format

    manifest_path = args.out_dir / "manifest.csv"
    audit_path = args.out_dir / "leakage_audit.json"
    df.to_csv(manifest_path, index=False)
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Wrote {manifest_path} ({len(df)} images) and {audit_path} (leakage_free=True)")


if __name__ == "__main__":
    main()
