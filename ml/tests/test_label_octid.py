from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ml.data.label_octid import label_originals


def test_originals_get_the_label_of_their_processed_copy(tmp_path: Path) -> None:
    originals, processed = tmp_path / "originals", tmp_path / "processed"
    originals.mkdir()
    for i, folder in enumerate(["Normal", "Normal", "MH", "AMD"]):
        blocks = (np.random.default_rng(i).random((10, 15)) * 255).astype(np.uint8)
        scan = Image.fromarray(blocks).resize((750, 500), Image.Resampling.BICUBIC)
        scan.save(originals / f"octid_0_{i}.jpg", quality=92)
        (processed / folder).mkdir(parents=True, exist_ok=True)
        if i != 3:  # the last original has no copy, so it must be left out rather than guessed
            scan.crop((125, 0, 625, 500)).resize((224, 224)).save(processed / folder / f"{i}.jpeg")
    rows = label_originals(originals, processed)
    assert dict(zip(rows.filename, rows.finding, strict=True)) == {
        "octid_0_0.jpg": "Normal",
        "octid_0_1.jpg": "Normal",
        "octid_0_2.jpg": "MH",
    }
    assert rows.label.tolist() == ["NORMAL", "NORMAL", "OTHER"]
    assert set(rows.split) == {"test"}
    assert rows.patient_id.isna().all(), "OCTID does not say who is who, so nobody may count its scans as people"
