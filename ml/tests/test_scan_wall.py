from __future__ import annotations

import numpy as np
import pandas as pd

from ml.report_card import UNCLEAR
from ml.scan_wall import LOOKS, arrange, columns_for, paint


def test_every_scan_gets_one_tile_grouped_by_what_it_shows() -> None:
    labels = ["CNV", "NORMAL", UNCLEAR, "OTHER", "DRUSEN", "NORMAL", "DME", "DRUSEN"]
    rows = pd.DataFrame({"label": labels, "filename": list("abcdefgh")})
    wall = arrange(rows)
    assert wall.label.tolist() == ["NORMAL", "NORMAL", "DRUSEN", "DRUSEN", "DME", "CNV", "OTHER", UNCLEAR]
    assert sorted(wall.filename) == list("abcdefgh")
    assert arrange(rows).filename.tolist() == wall.filename.tolist(), "the order must not change between runs"


def test_the_wall_is_about_four_times_wider_than_tall() -> None:
    for scans in (300, 4753, 9000):
        columns = columns_for(scans)
        rows = -(-scans // columns)
        assert 3.5 < 2 * columns / rows < 4.5


def test_mistakes_are_red_doubts_are_dim_and_unclear_labels_are_teal() -> None:
    tiles = np.full((5, 2, 4), 200, dtype=np.uint8)
    picture = np.asarray(paint(tiles, np.array(["right", "wrong", "unsure", "unclear", "right"]), columns=2))
    corners = [(0, 0), (0, 4), (2, 0), (2, 4), (4, 4)]
    right, wrong, unsure, unclear, empty = (picture[y, x].astype(int) for y, x in corners)
    assert right.tolist() == [200, 200, 200]
    assert wrong[0] > 200 and max(wrong[1:]) < 100
    assert unsure.tolist() == [round(200 * LOOKS["unsure"][1][0])] * 3
    assert unclear[0] < 0.75 * unclear[1] and unclear[0] < 0.75 * unclear[2]
    assert empty.tolist() == [0, 0, 0]
