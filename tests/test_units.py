"""Unit tests for three building blocks: occlusion order, blur estimate, leave-one-out residuals."""
from types import SimpleNamespace

import cv2
import numpy as np

from part_presence.edges import estimate_blur
from part_presence.io_utils import Part
from part_presence.masks import geometry_from_masks
from part_presence.placement import _loo_residual


def test_nut_on_mostly_hidden_washer_is_its_child():
    # a large plate, a washer of which only a thin ring shows, and a nut covering the rest of it:
    # the washer shows less area than the nut, but the nut sits on it
    H, W = 400, 400
    plate = np.zeros((H, W), bool)
    plate[40:360, 40:360] = True
    washer = np.zeros((H, W), np.uint8)
    cv2.circle(washer, (200, 200), 60, 1, -1)
    nut = np.zeros((H, W), np.uint8)
    a = np.arange(6) * np.pi / 3
    cv2.fillPoly(nut, [np.stack([200 + 54 * np.cos(a), 200 + 54 * np.sin(a)], 1).round().astype(np.int32)], 1)
    washer = washer.astype(bool) & ~nut.astype(bool)
    nut = nut.astype(bool)
    plate &= ~(washer | nut)
    parts = [Part("plate", 1), Part("washer_1", 2), Part("nut_1", 3)]
    masks = {1: plate, 2: washer, 3: nut}
    assert washer.sum() < nut.sum()
    geoms, _ = geometry_from_masks(parts, masks, {1: 1, 2: 1, 3: 1}, (H, W))
    assert geoms[3].parents == [2]
    assert geoms[2].parents == [1]
    # the washer keeps only its own outer outline, not the edge the nut draws on it
    r = np.hypot(geoms[2].points[:, 0] - 200, geoms[2].points[:, 1] - 200)
    assert r.min() > 56


def _edges_image(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((600, 800, 3), 60, np.uint8)
    for _ in range(40):
        x, y = rng.integers(20, 700), rng.integers(20, 500)
        cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(20, 90)), int(y + rng.integers(20, 90))),
                      tuple(int(c) for c in rng.integers(100, 255, 3)), -1)
    return img


def test_blur_estimate():
    img = _edges_image()
    assert estimate_blur(img) < 1.0
    for s in (2.0, 4.0):
        est = estimate_blur(cv2.GaussianBlur(img, (0, 0), s))
        assert abs(est - s) < 0.25 * s + 0.5, (s, est)


def _geom(name, c, d=40.0):
    return SimpleNamespace(part=SimpleNamespace(name=name), centroid=c, diameter=d, parents=[], children=[])


def test_leave_one_out_residual_does_not_fake_certainty():
    # four parts, one displaced by 12 px: fitted together, a 4-parameter model would absorb much of
    # the displacement; predicted from the other three it shows in full
    cents = {1: (100.0, 100.0), 2: (300.0, 110.0), 3: (110.0, 300.0), 4: (310.0, 310.0)}
    geoms = {v: _geom(f"bolt_{v}", c) for v, c in cents.items()}
    meas = {v: {"shift": (2.0, 1.0)} for v in cents}
    meas[4] = {"shift": (2.0 + 12.0, 1.0)}
    r4 = _loo_residual(4, meas[4]["shift"], meas, geoms)
    assert abs(np.hypot(*r4) - 12.0) < 1.0
    r1 = _loo_residual(1, meas[1]["shift"], meas, geoms)
    assert np.hypot(*r1) < 1.0


def test_drift_models_follow_perspective():
    # a 3 x 2 grid seen with shear: the affine and local models predict a corner from the others,
    # the similarity model cannot
    from part_presence.placement import _predict
    src = np.float32([[x, y] for y in (100, 400) for x in (100, 400, 700)])
    A = np.float32([[1.0, 0.03], [0.0, 1.0]])
    dst = src @ A.T
    q, others = src[5], np.delete(src, 5, 0)
    od = np.delete(dst, 5, 0)
    assert np.hypot(*(_predict("affine", others, od, q) - dst[5])) < 0.5
    assert np.hypot(*(_predict("partial", others, od, q) - dst[5])) > 2.0


def test_score_uncertainty_grows_with_blur_and_shrinks_with_outline_length():
    from part_presence.detector import PresenceDetector
    d = PresenceDetector()
    sharp, blurred = d.score_se(0.35, 220, 0.5), d.score_se(0.35, 220, 4.5)
    assert blurred > 1.4 * sharp
    assert d.score_se(0.35, 800, 0.5) < 0.6 * sharp
    # a missing bolt that scores 0.37 in a defocused photo must not be reported with high confidence
    assert 0.37 - d.cfg.outline_threshold < d.cfg.band_k * d.score_se(0.37, 227, 4.7)


def test_directional_blur_catches_motion_blur():
    img = _edges_image(1)
    k = np.full((1, 15), 1.0 / 15, np.float32)          # horizontal camera shake, sigma about 4.3 px
    shaken = cv2.filter2D(img, -1, k)
    overall, worst = estimate_blur(shaken, directional=True)
    assert worst > 3.0 and worst > overall + 1.0, (overall, worst)
    o2, w2 = estimate_blur(img, directional=True)
    assert w2 < 1.0
