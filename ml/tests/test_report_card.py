from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image

from ml.report_card import UNCLEAR, UPLOADS, marking_labels, missed, old_warning, summarise

CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]


def answers(*rows: tuple[str, float]) -> np.ndarray:
    """One row of probabilities per (answer, confidence)."""
    probs = np.zeros((len(rows), len(CLASSES)))
    for row, (answer, confidence) in zip(probs, rows, strict=True):
        row[:] = (1 - confidence) / (len(CLASSES) - 1)
        row[CLASSES.index(answer)] = confidence
    return probs


def test_answers_are_counted_the_way_a_visitor_gets_them() -> None:
    labels = ["DRUSEN", "DRUSEN", "CNV", "ERM", "ERM", "NORMAL", "NORMAL"]
    probs = answers(
        ("NORMAL", 0.95), ("NORMAL", 0.6), ("CNV", 0.9), ("NORMAL", 0.9), ("DME", 0.85), ("NORMAL", 0.99), ("CNV", 0.7)
    )
    card = summarise(probs, probs.max(axis=1) < 0.8, labels, CLASSES)
    # Columns are the four answers and then "not sure". The rows below the four are other diseases and unclear labels.
    assert card["answers"] == [
        [1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 1, 0, 1, 0],
        [0, 0, 0, 0, 0],
    ]
    assert card["scans"] == 7


def test_a_diagnosis_that_overlaps_an_answer_is_not_called_another_disease() -> None:
    rows = pd.DataFrame(
        [
            ("CNV", "AMD:MNV"),
            (None, "AMD:MNV_suspected"),
            (None, "RVO:ME"),
            ("OTHER", "VID:MH"),
            ("OTHER", "DR"),
            ("NORMAL", None),
        ],
        columns=["label", "finding"],
    )
    labels = marking_labels(rows).tolist()
    assert labels == ["CNV", UNCLEAR, "OTHER", "OTHER", UNCLEAR, "NORMAL"]
    probs = answers(("CNV", 0.9), ("CNV", 0.9), ("DME", 0.9), ("CNV", 0.5), ("DME", 0.9), ("NORMAL", 0.9))
    *_, other, unclear = summarise(probs, probs.max(axis=1) < 0.8, labels, CLASSES)["answers"]
    assert other == [0, 1, 0, 0, 1]
    assert unclear == [1, 1, 0, 0, 0]


def test_first_guesses_are_scored_only_where_a_right_answer_exists() -> None:
    labels = ["CNV", "DME", "ERM", "NORMAL"]
    probs = answers(("CNV", 0.9), ("DRUSEN", 0.5), ("CNV", 0.9), ("NORMAL", 0.9))
    card = summarise(probs, probs.max(axis=1) < 0.8, labels, CLASSES)
    assert card["first_guess_right"] == 2
    assert sum(map(sum, card["answers"][:4])) == 3


def test_the_previous_model_is_unsure_only_where_its_own_warning_showed() -> None:
    calm, torn = [9.0, 0.0, 0.0, 0.0], [1.0, 0.9, 0.8, 0.9]
    warned = old_warning(np.array([calm, torn]), {"energy_threshold": 0.0, "entropy_threshold": 1.0}, temperature=1.0)
    assert warned.tolist() == [False, True]


def test_only_sick_scans_confidently_called_normal_are_listed_as_missed() -> None:
    rows = pd.DataFrame(
        {
            "filename": ["a.jpg", "b.jpg", "c.jpg", "d.jpg"],
            "label": ["DRUSEN", "DRUSEN", "NORMAL", "OTHER"],
            "finding": [None, None, None, "VID:MH"],
            "source": ["kermany", "kermany", "octdl", "octdl"],
        }
    )
    probs = answers(("NORMAL", 0.91), ("NORMAL", 0.7), ("NORMAL", 0.99), ("NORMAL", 0.85))
    assert missed(rows, probs, probs.max(axis=1) < 0.8, CLASSES) == [
        {"source": "kermany", "file": "a.jpg", "truth": "DRUSEN", "confidence": 0.91},
        {"source": "octdl", "file": "d.jpg", "truth": "VID:MH", "confidence": 0.85},
    ]


def test_every_upload_change_keeps_a_readable_picture() -> None:
    scan = Image.fromarray((np.random.default_rng(0).random((248, 384)) * 255).astype(np.uint8)).convert("RGB")
    assert len(UPLOADS) >= 16
    for name, change in UPLOADS.items():
        changed = change(scan)
        assert changed.mode == "RGB", name
        assert min(changed.size) >= 48, name
