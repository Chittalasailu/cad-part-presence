"""End-to-end check on a synthetic scene: a plate with five hex nuts, one left out of the photo.

The CAD render and the photo use different colours, lighting and noise (as in
the real data), and the photo is shifted by a few pixels, so the test also
exercises the alignment step.
"""
import json

import cv2
import numpy as np
import pytest

from part_presence.detector import ABSENT, PRESENT, Config, PresenceDetector
from part_presence.io_utils import imwrite

W, H = 1400, 1000
PLATE = np.array([[220, 160], [1180, 190], [1160, 860], [240, 840]], np.int32)
NUTS = {2: (420, 360), 3: (980, 380), 4: (430, 690), 5: (960, 680), 6: (700, 520)}
R = 46


def hexagon(c, r, rot=0.0):
    a = np.deg2rad(rot) + np.arange(6) * np.pi / 3
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1).round().astype(np.int32)


def render(colours, skip=(), shift=(0, 0), noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    img = np.empty((H, W, 3), np.uint8)
    img[:] = colours["bg"]
    if noise:   # textured background like the carpet in the photos
        tex = cv2.GaussianBlur(rng.normal(0, 40, (H, W)).astype(np.float32), (0, 0), 3)
        img = np.clip(img + tex[..., None], 0, 255).astype(np.uint8)
    M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    layer = np.zeros((H, W, 3), np.uint8)
    lmask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(layer, [PLATE], colours["plate"])
    cv2.fillPoly(lmask, [PLATE], 255)
    for v, c in NUTS.items():
        if v in skip:
            continue
        cv2.circle(layer, c, int(R * 1.35), colours["washer"], -1, cv2.LINE_AA)
        cv2.circle(layer, c, int(R * 1.35), colours["edge"], 2, cv2.LINE_AA)
        cv2.fillPoly(layer, [hexagon(c, R, 15)], colours["nut"], cv2.LINE_AA)
        cv2.polylines(layer, [hexagon(c, R, 15)], True, colours["edge"], 3, cv2.LINE_AA)
        cv2.circle(lmask, c, int(R * 1.35), 255, -1)
    layer = cv2.warpAffine(layer, M, (W, H))
    lmask = cv2.warpAffine(lmask, M, (W, H)) > 0
    img[lmask] = layer[lmask]
    if noise:
        img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
        img = cv2.GaussianBlur(img, (0, 0), 1.0)
    return img


def label_mask():
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [PLATE], 1)
    for v, c in NUTS.items():
        cv2.circle(m, c, int(R * 1.35), v, -1)      # washer + nut share one label here
    return m


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    d = tmp_path_factory.mktemp("synthetic")
    cad = render({"bg": (0, 0, 0), "plate": (120, 90, 60), "washer": (150, 150, 150),
                  "nut": (110, 110, 110), "edge": (40, 40, 40)})
    real = render({"bg": (90, 120, 150), "plate": (95, 100, 105), "washer": (185, 185, 180),
                   "nut": (160, 160, 155), "edge": (60, 60, 60)}, skip=(4,), shift=(9, -6), noise=6, seed=1)
    imwrite(str(d / "s_CAD.png"), cad)
    imwrite(str(d / "s_Real.png"), real)
    imwrite(str(d / "s_Mask.png"), label_mask())
    parts = [{"Name": "plate", "StencilValue": 1}] + \
            [{"Name": f"hex_nut_{v - 1}", "StencilValue": v} for v in NUTS]
    (d / "s_PartNamesToPixelMap.json").write_text(json.dumps({"s_Mask.png": parts}))
    return d


def test_missing_nut_is_found(scene):
    det = PresenceDetector(Config(work_max_dim=1400))
    res, ctx = det.detect(str(scene / "s_Real.png"), str(scene / "s_CAD.png"),
                          str(scene / "s_Mask.png"), str(scene / "s_PartNamesToPixelMap.json"))
    status = {p.value: p.status for p in res.parts}
    assert status[4] == ABSENT, res.parts
    for v in (1, 2, 3, 5, 6):
        assert status[v] == PRESENT, [p for p in res.parts if p.value == v]
    assert res.registration["method"].startswith("oriented"), res.registration
    tx, ty = res.registration["matrix_full_res"][0][2], res.registration["matrix_full_res"][1][2]
    assert abs(tx - 9) < 3 and abs(ty + 6) < 3, res.registration


def test_outputs_render(scene):
    from part_presence.visualize import make_outputs
    res, ctx = PresenceDetector(Config(work_max_dim=1000)).detect(
        str(scene / "s_Real.png"), str(scene / "s_CAD.png"),
        str(scene / "s_Mask.png"), str(scene / "s_PartNamesToPixelMap.json"))
    out = make_outputs(ctx, res, "synthetic")
    assert set(out) == {"real_annotated", "cad_annotated", "absent_only", "panel"}
    for img in out.values():
        assert img.ndim == 3 and img.shape[2] == 3 and img.size > 0


# --------------------------------------------------------------------------- Problem 2 prototype
def _bench_scene(tmp_path_factory, kind):
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir, "benchmark"))
    import scenes
    d = tmp_path_factory.mktemp(kind)
    info = scenes.synthetic_scene(str(d), 3, kind)
    p = info["paths"]
    res, _ = PresenceDetector().detect(p["real"], p["cad"], p["mask"], p["json"])
    return info, {q.value: q for q in res.parts}, res


@pytest.mark.parametrize("kind,verdict", [("move_large", "MISPLACED"), ("resize_1.20", "WRONG_SIZE"),
                                          ("nut_0.80", "WRONG_SIZE")])
def test_placement_flags_the_edited_part_only(tmp_path_factory, kind, verdict):
    info, parts, res = _bench_scene(tmp_path_factory, kind)
    assert res.registration["placement"]["location_judgeable"], res.registration["placement"]
    for v in info["modified"]:
        assert parts[v].status == PRESENT and parts[v].placement == verdict, parts[v]
    for v, q in parts.items():
        if v not in info["modified"] and q.placement is not None:
            assert q.placement == "OK", q


def test_moved_part_offset_is_measured(tmp_path_factory):
    import numpy as np
    info, parts, _ = _bench_scene(tmp_path_factory, "move_large")
    applied = np.hypot(*info["applied"]["offset_cad_px"])
    for v in info["modified"]:
        assert abs(np.hypot(*parts[v].offset_px) - applied) < 0.15 * applied, (parts[v].offset_px, applied)


def test_missing_nut_is_found_in_a_blurred_photo(scene):
    blurred = cv2.GaussianBlur(cv2.imread(str(scene / "s_Real.png")), (0, 0), 4.0)
    imwrite(str(scene / "s_blur_Real.png"), blurred)
    res, _ = PresenceDetector(Config(work_max_dim=1400)).detect(
        str(scene / "s_blur_Real.png"), str(scene / "s_CAD.png"),
        str(scene / "s_Mask.png"), str(scene / "s_PartNamesToPixelMap.json"))
    assert res.registration["blur_px"] > 2.5, res.registration
    status = {p.value: p.status for p in res.parts}
    assert status[4] == ABSENT, res.parts
    for v in (1, 2, 3, 5, 6):
        assert status[v] == PRESENT, [p for p in res.parts if p.value == v]


def test_wrong_cad_for_photo_is_flagged(scene, tmp_path):
    """A photo of something else must not get confident verdicts from this CAD view."""
    rng = np.random.default_rng(7)
    other = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3), dtype=np.uint8), (0, 0), 2)
    cv2.rectangle(other, (100, 600), (700, 950), (200, 60, 60), -1)
    imwrite(str(tmp_path / "other_Real.png"), other)
    det = PresenceDetector(Config(work_max_dim=1000))
    with pytest.warns(UserWarning, match="match the photo's edges poorly"):
        res, _ = det.detect(str(tmp_path / "other_Real.png"), str(scene / "s_CAD.png"),
                            str(scene / "s_Mask.png"), str(scene / "s_PartNamesToPixelMap.json"))
    assert any("poorly" in w for w in res.input_check["warnings"])
    assert all(p.confidence == "low" for p in res.parts if p.status != "NOT_VISIBLE")

    good, _ = det.detect(str(scene / "s_Real.png"), str(scene / "s_CAD.png"),
                         str(scene / "s_Mask.png"), str(scene / "s_PartNamesToPixelMap.json"))
    assert not good.input_check.get("warnings")
    from part_presence.visualize import _warning_banner
    assert len(_warning_banner(res, 800)) == 1 and _warning_banner(good, 800) == []
