from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ml.data.merge_octdl import find_patients, label_for, split_by_patient


def write_scan(path: Path, seed: int) -> Image.Image:
    blocks = (np.random.default_rng(seed).random((10, 26)) * 255).astype(np.uint8)
    scan = Image.fromarray(blocks).resize((520, 200), Image.Resampling.BICUBIC)
    path.parent.mkdir(parents=True, exist_ok=True)
    scan.save(path, quality=92)
    return scan


@pytest.fixture
def scans(tmp_path: Path) -> tuple[list[Path], Path, list[str]]:
    """Twelve renamed scans of four patients, and a cropped, smaller copy that still carries the patient IDs."""
    paths, patients = [], []
    for i in range(12):
        patient = str(7000 + i // 3)
        path = tmp_path / "scans" / f"amd_e_{i + 1}.jpg"
        scan = write_scan(path, seed=i)
        copy = tmp_path / "named" / "AMD" / f"amd_{patient}_{i % 3 + 1}.jpg"
        copy.parent.mkdir(parents=True, exist_ok=True)
        scan.crop((160, 0, 360, 200)).resize((224, 224)).save(copy)
        paths.append(path)
        patients.append(patient)
    return paths, tmp_path / "named", patients


def test_patients_are_recovered_from_the_named_copy(scans: tuple[list[Path], Path, list[str]]) -> None:
    paths, named, patients = scans
    assert find_patients(paths, named) == patients


def test_a_scan_without_a_copy_takes_the_patient_its_neighbours_agree_on(
    scans: tuple[list[Path], Path, list[str]],
) -> None:
    paths, named, patients = scans
    (named / "AMD" / "amd_7001_2.jpg").unlink()  # the middle scan of patient 7001
    (named / "AMD" / "amd_7002_1.jpg").unlink()  # sits between patients 7001 and 7002
    expected: list[str | None] = [*patients]
    expected[6] = None
    assert find_patients(paths, named) == expected


@pytest.mark.parametrize(
    ("disease", "condition", "label"),
    [
        ("AMD", "drusen", "DRUSEN"),
        ("AMD", "MNV", "CNV"),
        ("AMD", "MNV_suspected", None),
        ("DME", "ME", "DME"),
        ("NO", "NO", "NORMAL"),
        ("ERM", "ERM", "OTHER"),
        ("RVO", "DRIL", "OTHER"),
        ("RVO", "ME", None),
        ("VID", "MH", "OTHER"),
        ("RAO", "none", "OTHER"),
    ],
)
def test_only_unambiguous_diagnoses_become_labels(disease: str, condition: str, label: str | None) -> None:
    assert label_for(disease, condition) == label


def test_no_patient_lands_in_two_splits() -> None:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"patient_id": rng.integers(0, 90, 400).astype(str)})
    frame["label"] = frame.patient_id.astype(int).mod(4).map(dict(enumerate(["CNV", "DME", "DRUSEN", "NORMAL"])))
    split = split_by_patient(frame, seed=1)
    assert split.groupby(frame.patient_id).nunique().max() == 1
    share = split.value_counts(normalize=True)
    assert 0.45 < share["train"] < 0.65
    assert 0.25 < share["test"] < 0.45
    assert share["val"] > 0.03
