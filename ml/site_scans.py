"""Prepare the website's scans: copy each original, crop a picture of it, and record what the model really answers.

Every scan comes from the test split, so the model has never seen these people. The words about each scan live in
``apps/web/src/lib/scans.ts`` under the same ids. Run ``ml.report_card`` first: its list of missed scans is used here.

    python -m ml.site_scans --bundle artifacts/active --manifest artifacts/splits/kermany_octdl/manifest.csv
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from PIL import Image

from ml.data.preprocessing import crop_retinal_band_with_box, preprocess_oct_pil
from ml.report_card import UPLOADS

PICKS = {
    "cnv": "CNV-417468-58.jpeg",
    "dme": "DME-269181-7.jpeg",
    "drusen": "DRUSEN-3439251-52.jpeg",
    "normal": "NORMAL-2362653-10.jpeg",
    "drusen-second-scanner": "amd_e_167.jpg",
    "normal-second-scanner": "norm_e_84.jpg",
    "macular-hole": "vid_mh_26.jpg",
    "membrane": "erm_21.jpg",
    "vein-occlusion": "rvo_8.jpg",
    "spot-domes": "amd_e_170.jpg",
    "spot-even": "norm_e_242.jpg",
    "spot-mound": "amd_f_71.jpg",
    "spot-tiny": "DRUSEN-224974-26.jpeg",
    "spot-nerve": "NORMAL-2636641-18.jpeg",
    "spot-barely": "amd_e_82.jpg",
}
STEPS = ("drusen", "Inside an app window")  # the upload that How it works follows from start to answer
SHOWABLE = {"kermany", "octdl"}  # both CC BY 4.0. The third collection's license does not clearly allow showing scans.
FRAME = 3  # pixels trimmed from every edge of a picture, because some originals carry a thin bright frame
MAPS = 6  # how many of a stage's maps How it works shows
WIDEST = 2.3  # crop empty rows until a picture is at least this many times wider than it is tall


def view_box(scan: Image.Image) -> tuple[int, int, int, int]:
    """What to show of a scan: the retina in the middle, without the empty black below it."""
    height = min(scan.height - 2 * FRAME, round(scan.width / WIDEST))
    _, (_, top, _, bottom), _ = crop_retinal_band_with_box(scan)
    start = min(max(FRAME, (top + bottom - height) // 2), scan.height - FRAME - height)
    return FRAME, start, scan.width - FRAME, start + height


def inner_maps(
    model_path: Path, x: np.ndarray, content: tuple[int, int, int, int]
) -> list[tuple[int, np.ndarray]]:
    """What the network makes of one scan after each of its four stages: how many maps, and a few of them, from 0 to 1.

    Each stage makes hundreds of maps. These are the ones with the clearest shapes on the scan itself, and no two of
    them alike.
    """
    model = onnx.load(str(model_path))
    ends: dict[str, str] = {}
    for node in model.graph.node:
        if node.op_type == "Add" and node.name.startswith("/stages/") and node.name.count("/") == 5:
            ends[node.name.split("/")[2]] = node.output[0]
    names = list(ends.values())
    known = {output.name for output in model.graph.output}
    model.graph.output.extend(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None) for name in names if name not in known
    )
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    stages = []
    for output in session.run(names, {"input": x}):
        maps = output[0]
        shrink = x.shape[-1] / maps.shape[-1]
        left, top, right, bottom = (round(edge / shrink) for edge in content)
        inside = maps[:, top:bottom, left:right]
        flat = inside - inside.mean(axis=(1, 2), keepdims=True)
        spread = (flat**2).sum(axis=(1, 2)) + 1e-9
        smooth = (flat[:, :, 1:] * flat[:, :, :-1]).sum(axis=(1, 2)) / spread
        smooth += (flat[:, 1:] * flat[:, :-1]).sum(axis=(1, 2)) / spread
        unit = (flat / np.sqrt(spread)[:, None, None]).reshape(len(maps), -1)
        chosen: list[int] = []
        for i in np.argsort(-smooth):
            if all(abs(unit[i] @ unit[j]) < 0.8 for j in chosen):
                chosen.append(int(i))
            if len(chosen) == MAPS:
                break
        low = np.percentile(inside[chosen], 1, axis=(1, 2))[:, None, None]
        high = np.percentile(inside[chosen], 99, axis=(1, 2))[:, None, None]
        stages.append((len(maps), np.clip((maps[chosen] - low) / (high - low + 1e-9), 0, 1)))
    return stages


def heat_map(result: dict[str, Any]) -> Image.Image:
    return Image.open(BytesIO(base64.b64decode(result["gradcam_overlay_data_url"].split(",")[1])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])  # type: ignore[union-attr]
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--web", type=Path, default=Path("apps/web"))
    args = parser.parse_args()

    sys.path.insert(0, "apps/api")
    from app.services.inference import InferenceEngine

    engine = InferenceEngine(args.bundle, Path("apps/api/app/data"))
    engine.load()
    rows = pd.read_csv(args.manifest, low_memory=False).set_index("filename")
    training = {
        source: {"scans": len(group), "patients": int(group.patient_id.nunique())}
        for source, group in rows[rows.split == "train"].groupby("source")
    }
    folder = args.web / "public" / "scans"
    folder.mkdir(parents=True, exist_ok=True)

    def save(picture: Image.Image, name: str, width: int, quality: int) -> str:
        picture.thumbnail((width, width))
        picture.save(folder / name, format="WEBP", quality=quality, method=6)
        return f"/scans/{name}"

    scans: dict[str, Any] = {}
    for key, filename in PICKS.items():
        row = rows.loc[filename]
        if row.split != "test":
            raise SystemExit(f"{filename} is in the {row.split} split. The site only shows scans new to the model.")
        source = Path(row.path)
        original = folder / f"{key}{source.suffix.lower().replace('.jpeg', '.jpg')}"
        original.write_bytes(source.read_bytes())
        with Image.open(source) as image:
            scan = image.convert("RGB")
        result = engine.predict(scan)
        overlay = heat_map(result)
        box = view_box(scan)
        shrink = overlay.height / scan.height
        view = scan.crop(box)
        heat = overlay.crop(tuple(round(edge * shrink) for edge in box))
        scans[key] = {
            "src": f"/scans/{original.name}",
            "view": save(view.copy(), f"{key}-view.webp", 1200, 78),
            "thumb": save(view.copy(), f"{key}-thumb.webp", 360, 70),
            "heat": save(heat, f"{key}-heat.webp", 1200, 78),
            "width": view.width,
            "height": view.height,
            "box": [round(edge / full, 4) for edge, full in zip(box, (*scan.size, *scan.size), strict=True)],
            "answer": {
                "code": result["predicted_class"],
                "confidence": result["confidence"],
                "unsure": result["ood"]["is_ood"],
            },
        }
        print(f"{key:24}{row.label!s:8}{row.get('finding')!s:12} -> {scans[key]['answer']}")

    def open_scan(filename: str) -> Image.Image:
        with Image.open(rows.loc[filename].path) as image:
            return image.convert("RGB")

    missed = []
    for i, miss in enumerate(json.loads((args.web / "src/data/results.json").read_text(encoding="utf-8"))["missed"]):
        src = None
        if miss["source"] in SHOWABLE:
            scan = open_scan(miss["file"])
            src = save(scan.crop(view_box(scan)), f"missed-{i}.webp", 1100, 74)
        missed.append({"source": miss["source"], "truth": miss["truth"], "confidence": miss["confidence"], "src": src})

    altered = open_scan(PICKS["drusen"])
    uploads = {
        name: save(change(altered), f"upload-{i}.webp", 420, 72) for i, (name, change) in enumerate(UPLOADS.items())
    }

    pick, change = STEPS
    upload = UPLOADS[change](open_scan(PICKS[pick]))
    _, box, _ = crop_retinal_band_with_box(upload)
    size = (engine.input_height, engine.input_width)
    result = engine.predict(upload)
    x, _, content = engine._preprocess_with_meta(upload)
    stages = inner_maps(args.bundle / "model.onnx", x, content)
    # One row for each stage, every map at its real size.
    sheet = Image.new("L", (MAPS * stages[0][1].shape[2], sum(maps.shape[1] for _, maps in stages)))
    row = 0
    for _, maps in stages:
        for i, picture in enumerate(maps):
            sheet.paste(Image.fromarray((255 * picture).astype(np.uint8)), (i * picture.shape[1], row))
        row += maps.shape[1]
    sheet.save(folder / "step-maps.webp", format="WEBP", lossless=True, method=6)
    steps = {
        "whole": save(upload.copy(), "step-whole.webp", 1200, 82),
        "heat": save(heat_map(result), "step-heat.webp", 1200, 82),
        "input": save(preprocess_oct_pil(upload, size), "step-input.webp", 1024, 82),
        "upload": list(upload.size),
        "box": [round(v / full, 4) for v, full in zip(box, (*upload.size, *upload.size), strict=True)],
        "size": [size[1], size[0]],
        "maps": "/scans/step-maps.webp",
        "stages": [{"maps": total, "shown": MAPS, "width": m.shape[2], "height": m.shape[1]} for total, m in stages],
        "probabilities": result["probabilities"],
    }
    out = args.web / "src" / "data" / "scans.json"
    report = {
        "model": engine.model_id,
        "scans": scans,
        "missed": missed,
        "uploads": uploads,
        "steps": steps,
        "training": training,
    }
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
