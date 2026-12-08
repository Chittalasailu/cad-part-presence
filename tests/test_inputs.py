"""Input parsing and validation."""
import json
import os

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


def test_part_type_keeps_size_in_name():
    assert part_type("Bolt_M8") != part_type("Bolt_M10")
    assert part_type("Bolts_M8_2") == part_type("Bolts_M8_1") == "bolts_m8"


def test_task_naming_pairs_files_by_prefix(tmp_path):
    from part_presence.io_utils import discover_cases
    for pre in ("a", "b"):
        for suffix in ("_CAD.png", "_Mask.png", "_PartNamesToPixelMap.json", "_Real.jpeg"):
            (tmp_path / f"{pre}{suffix}").write_bytes(b"")
    cases = {c.name: c for c in discover_cases(str(tmp_path))}
    assert len(cases) == 2
    for pre, c in zip("ab", sorted(cases.values(), key=lambda c: c.name)):
        files = [c.cad_path, c.mask_path, c.json_path, *c.real_paths]
        assert all(os.path.basename(f).startswith(pre + "_") for f in files), files


def test_exif_orientation_applied(tmp_path):
    from PIL import Image
    from part_presence.io_utils import imread_bgr
    im = Image.new("RGB", (40, 20), (255, 0, 0))
    exif = im.getexif()
    exif[0x0112] = 6                         # stored sideways, displayed rotated 90 deg
    p = tmp_path / "x_Real.jpeg"
    im.save(p, exif=exif)
    assert imread_bgr(str(p)).shape[:2] == (40, 20)


@pytest.mark.parametrize("bad", [{"outline_threshold": "0.3"}, {"register": 1}, {"size_range": [0.8]}, [1]])
def test_config_types_checked(tmp_path, bad):
    import run
    p = tmp_path / "settings.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(InputError):
        run.build_config(run.argparse.Namespace(config=str(p), no_register=False,
                                                outline_threshold=None, appearance_z=None))


def test_config_numbers_accepted(tmp_path):
    import run
    p = tmp_path / "settings.json"
    p.write_text(json.dumps({"outline_threshold": 1, "size_range": [0.8, 1.2], "check_placement": False}))
    cfg = run.build_config(run.argparse.Namespace(config=str(p), no_register=False,
                                                  outline_threshold=None, appearance_z=None))
    assert cfg.outline_threshold == 1.0 and cfg.size_range == (0.8, 1.2) and cfg.check_placement is False


def test_evaluate_fails_without_results(tmp_path, monkeypatch):
    import evaluate
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps({"Case/photo.png": [3]}))
    monkeypatch.setattr("sys.argv", ["evaluate.py", "--out", str(tmp_path / "empty"), "--gt", str(gt)])
    assert evaluate.main() == 1
