"""Input parsing and validation."""
import json

import numpy as np
import pytest

from part_presence.appearance import part_type
from part_presence.io_utils import (InputError, Part, check_mask_against_parts, imwrite,
                                    load_part_map, read_label_mask)


def _write(tmp_path, obj, name="map.json"):
    p = tmp_path / name
    p.write_text(json.dumps(obj), encoding="utf-8")
    return str(p)


@pytest.mark.parametrize("obj", [
    {"Mask_00_00.bmp": [{"NodeId": 1, "Name": "box", "StencilValue": 2}, {"Name": "nut_1", "StencilValue": 7}]},
    [{"Name": "box", "StencilValue": 2}, {"Name": "nut_1", "StencilValue": 7}],
    {"box": 2, "nut_1": 7},
])
def test_part_map_layouts(tmp_path, obj):
    parts = load_part_map(_write(tmp_path, obj))
    assert [(p.name, p.value) for p in parts] == [("box", 2), ("nut_1", 7)]


def test_duplicate_values_rejected(tmp_path):
    with pytest.raises(InputError, match="share a pixel value"):
        load_part_map(_write(tmp_path, [{"Name": "a", "StencilValue": 3}, {"Name": "b", "StencilValue": 3}]))


def test_zero_value_rejected(tmp_path):
    with pytest.raises(InputError, match="> 0"):
        load_part_map(_write(tmp_path, {"a": 0}))


def test_unknown_layout_rejected(tmp_path):
    with pytest.raises(InputError):
        load_part_map(_write(tmp_path, {"a": "x"}))


def test_mask_red_channel(tmp_path):
    m = np.zeros((20, 30, 3), np.uint8)
    m[5:10, 5:10, 2] = 7                     # BGR: red channel
    p = str(tmp_path / "m.png")
    imwrite(p, m)
    lab = read_label_mask(p)
    assert lab.shape == (20, 30) and lab[7, 7] == 7 and lab.sum() == 7 * 25


def test_mask_grey_rgb(tmp_path):
    m = np.zeros((20, 30, 3), np.uint8)
    m[5:10, 5:10] = 9
    p = str(tmp_path / "m.png")
    imwrite(p, m)
    assert read_label_mask(p)[7, 7] == 9


def test_colour_coded_mask_rejected(tmp_path):
    m = np.zeros((20, 30, 3), np.uint8)
    m[0:5, 0:5] = (10, 0, 200)
    m[10:15, 10:15] = (0, 120, 30)
    p = str(tmp_path / "m.png")
    imwrite(p, m)
    with pytest.raises(InputError, match="colour-coded"):
        read_label_mask(p)


def test_mask_json_mismatch():
    lab = np.zeros((10, 10), np.int32)
    lab[2:4, 2:4] = 50
    with pytest.raises(InputError, match="belong together"):
        check_mask_against_parts(lab, [Part("a", 1), Part("b", 2)])
    lab[5:7, 5:7] = 2
    chk = check_mask_against_parts(lab, [Part("a", 1), Part("b", 2)])
    assert chk == {"json_values": 2, "found_in_mask": 1, "mask_values_not_in_json": [50]}


@pytest.mark.parametrize("name,expected", [
    ("large_washer_3", "large_washer"),
    ("M10_nuts_5", "m10_nuts"),
    ("hex nut style 1 gradeab_iso-7_BRep_1.021", part_type("hex nut style 1 gradeab_iso-7_BRep_1.003")),
])
def test_part_type_groups_copies(name, expected):
    assert part_type(name) == expected
