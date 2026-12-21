"""Fetch and materialize open-access Kermany OCT2017 Parquet shards from Hugging Face.

Preserves original patient-ID filenames (e.g. CNV-1032178-1.jpeg) so
`ml.data.prepare_splits` can enforce strict patient-disjoint splits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "zacharielegault/Kermany2017-OCT"
DEFAULT_CLASSES = ("CNV", "DME", "DRUSEN", "NORMAL")


def extract_shard(parquet_path: Path, out_root: Path, class_names: tuple[str, ...]) -> int:
    pf = pq.ParquetFile(parquet_path)
    meta_raw = pf.schema_arrow.metadata.get(b"huggingface") if pf.schema_arrow.metadata else None
    names = class_names
    if meta_raw:
        meta = json.loads(meta_raw.decode("utf-8"))
        hf_names = meta.get("info", {}).get("features", {}).get("label", {}).get("names")
        if hf_names:
            names = tuple(str(n).upper() for n in hf_names)

    for cls in names:
        (out_root / cls).mkdir(parents=True, exist_ok=True)

    written = 0
    for rg in range(pf.num_row_groups):
        table = pf.read_row_group(rg, columns=["image", "label"])
        images = table["image"].to_pylist()
        labels = table["label"].to_pylist()
        for idx, (img_rec, label_idx) in enumerate(zip(images, labels, strict=True)):
            cls = names[int(label_idx)]
            raw_bytes = img_rec.get("bytes")
            filename = Path(str(img_rec.get("path") or f"{cls}-unknown-{rg}_{idx}.jpeg")).name
            if not raw_bytes:
                continue
            target = out_root / cls / filename
            if not target.exists():
                target.write_bytes(raw_bytes)
                written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Kermany OCT2017 Parquet shards from Hugging Face.")
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--out-dir", type=Path, default=Path("data/kermany_hf"))
    parser.add_argument("--split", choices=["test", "train", "all"], default="test")
    parser.add_argument("--max-train-shards", type=int, default=2, help="0 = all train shards")
    args = parser.parse_args()

    api = HfApi()
    info = api.dataset_info(args.repo_id)
    files = sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".parquet"))

    selected: list[str] = []
    if args.split in ("test", "all"):
        selected.extend(f for f in files if "/test-" in f or f.startswith("test-"))
    if args.split in ("train", "all"):
        train_files = [f for f in files if "/train-" in f or f.startswith("train-")]
        if args.max_train_shards > 0:
            train_files = train_files[: args.max_train_shards]
        selected.extend(train_files)

    total = 0
    for rel in selected:
        print(f"Downloading/reading {rel} ...")
        local_parquet = Path(hf_hub_download(repo_id=args.repo_id, filename=rel, repo_type="dataset"))
        count = extract_shard(local_parquet, args.out_dir, DEFAULT_CLASSES)
        total += count
        print(f"  Extracted {count} images from {rel}")
    print(f"Done. Total newly extracted images: {total} -> {args.out_dir}")


if __name__ == "__main__":
    main()
