"""Scenario generators for the benchmark.

Two kinds of scenario, neither used while the method was developed:

1. Edits of the supplied photos (presence check on real images):
   - remove a part (and whatever sits on it) by inpainting it from its surroundings,
   - move a part with what sits on it to a free spot on its parent,
   - resize a part with what sits on it about its centre,
   - global degradations: darker, brighter, low contrast, colour cast, blur,
     noise, strong JPEG, half resolution, a small rotation.
   Edited parts are cut out with the aligned CAD mask, so the edits are
   approximate (shadows and reflections stay behind), like the hand edits in
   the supplied test images.

2. Synthetic scenes where the CAD view matches the camera (placement check):
   a plate with washers and hex nuts on a textured background. The "photo"
   uses other colours, lighting, noise, blur, randomly turned nuts, a random
   global similarity transform and a slight perspective tilt, so the
   detector still has to align and cope with a domain gap.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

import cv2
import numpy as np

from part_presence.io_utils import imwrite


# ----------------------------------------------------------------------------- photo edits
def full_res_mask(ctx, v: int) -> np.ndarray:
    H, W = ctx.real.shape[:2]
    return cv2.resize(ctx.geoms[v].mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0


def descendants(geoms, v: int) -> List[int]:
    out, todo = [], list(geoms[v].children)
    while todo:
        c = todo.pop()
        if c not in out:
            out.append(c)
            todo += list(geoms[c].children)
    return out


def _disk(r: int):
    r = max(1, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def inpaint(img: np.ndarray, mask: np.ndarray, D: float) -> np.ndarray:
    """Fill mask from its surroundings (on a crop, for speed)."""
    m = cv2.dilate(mask.astype(np.uint8), _disk(max(5, 0.10 * D)))
    ys, xs = np.nonzero(m)
    pad = int(0.5 * D) + 20
    H, W = m.shape
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, H)
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, W)
    out = img.copy()
    crop = np.ascontiguousarray(img[y0:y1, x0:x1])
    mc = np.ascontiguousarray(m[y0:y1, x0:x1])
    # inpaint at reduced size, then paste back: TELEA is slow on large holes
    f = min(1.0, 300.0 / max(crop.shape[:2]))
    if f < 1.0:
        small = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        ms = cv2.resize(mc, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
        filled = cv2.inpaint(small, cv2.dilate(ms, _disk(1)), 5, cv2.INPAINT_TELEA)
        filled = cv2.resize(filled, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_CUBIC)
        rng = np.random.default_rng(0)   # restore some sensor noise so the patch is not unnaturally smooth
        noise = rng.normal(0, 2.0, filled.shape)
        filled = np.clip(filled + noise, 0, 255).astype(np.uint8)
    else:
        filled = cv2.inpaint(crop, mc, 5, cv2.INPAINT_TELEA)
    a = cv2.GaussianBlur(mc.astype(np.float32), (0, 0), max(1.0, 0.02 * D))[..., None]
    out[y0:y1, x0:x1] = (filled * a + crop * (1 - a)).astype(np.uint8)
    return out


def paste(bg: np.ndarray, src: np.ndarray, mask: np.ndarray, M: np.ndarray, D: float) -> np.ndarray:
    """Composite src (with its feathered mask) onto bg after the 2x3 transform M."""
    H, W = bg.shape[:2]
    m = cv2.dilate(mask.astype(np.uint8), _disk(max(3, 0.05 * D))).astype(np.float32)
    a = cv2.GaussianBlur(m, (0, 0), max(1.0, 0.015 * D))
    ws = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    wa = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR)[..., None]
    return (ws * wa + bg * (1 - wa)).astype(np.uint8)


def unit_mask(ctx, values) -> np.ndarray:
    m = np.zeros(ctx.real.shape[:2], bool)
    for v in values:
        m |= full_res_mask(ctx, v)
    return m


def unit_diameter_full(ctx, v) -> float:
    return ctx.geoms[v].diameter / ctx.scale


def free_direction(ctx, unit: List[int], dist_work: float) -> Tuple[float, float] | None:
    """A shift (working px) that keeps the unit on its parent and off every other part."""
    g = ctx.geoms[unit[0]]
    um = np.zeros_like(g.mask)
    for v in unit:
        um |= ctx.geoms[v].mask
    others = np.zeros_like(um)
    parent = np.zeros_like(um)
    for v, q in ctx.geoms.items():
        if not q.visible or v in unit:
            continue
        if v in g.parents:
            parent |= q.mask
        else:
            others |= q.mask
    others = cv2.dilate(others.astype(np.uint8), _disk(4)) > 0
    H, W = um.shape
    for frac in (1.0, 0.8):
        for ang in np.deg2rad(np.arange(0, 360, 30)):
            dx, dy = frac * dist_work * np.cos(ang), frac * dist_work * np.sin(ang)
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            mm = cv2.warpAffine(um.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0
            if mm.sum() < 0.95 * um.sum():
                continue
            if (mm & others).any():
                continue
            if parent.any() and (mm & parent).sum() < 0.97 * mm.sum():
                continue
            return float(dx), float(dy)
    return None


def perturb(img: np.ndarray, kind: str) -> np.ndarray:
    f = img.astype(np.float32)
    if kind == "darker":
        f = f * 0.55
    elif kind == "brighter":
        f = 255.0 * (f / 255.0) ** 0.6
    elif kind == "low_contrast":
        f = 0.55 * f + 0.45 * f.mean()
    elif kind == "colour_cast":
        f = f * np.float32([0.85, 1.0, 1.18])
    elif kind == "blur":
        f = cv2.GaussianBlur(f, (0, 0), 0.0015 * max(img.shape[:2]) * 2)
    elif kind == "noise":
        f = f + np.random.default_rng(1).normal(0, 12, f.shape)
    elif kind == "jpeg_q30":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 30])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif kind == "blur_0.25pct":
        f = cv2.GaussianBlur(f, (0, 0), 0.0025 * max(img.shape[:2]))
    elif kind == "defocus":
        r = max(1, int(round(0.004 * max(img.shape[:2]))))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)).astype(np.float32)
        f = cv2.filter2D(f, -1, k / k.sum())
    elif kind == "motion_blur":
        n = max(3, int(round(0.008 * max(img.shape[:2]))))
        k = np.zeros((n, n), np.float32)
        cv2.line(k, (0, n - 1), (n - 1, int(round(n * 0.4))), 1.0, 1)
        f = cv2.filter2D(f, -1, k / k.sum())
    elif kind == "noise_20":
        f = f + np.random.default_rng(2).normal(0, 20, f.shape)
    elif kind == "gamma_dark":
        f = 255.0 * (f / 255.0) ** 1.8
    elif kind == "warm_light":
        f = f * np.float32([1.15, 1.0, 0.85])
    elif kind == "jpeg_q15":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 15])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif kind == "rotate_-2.5deg":
        H, W = img.shape[:2]
        R = cv2.getRotationMatrix2D((W / 2, H / 2), -2.5, 1.0)
        return cv2.warpAffine(img, R, (W, H), borderMode=cv2.BORDER_REFLECT)
    elif kind == "half_res":
        return cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    elif kind == "rotate_1.5deg":
        H, W = img.shape[:2]
        R = cv2.getRotationMatrix2D((W / 2, H / 2), 1.5, 1.0)
        return cv2.warpAffine(img, R, (W, H), borderMode=cv2.BORDER_REFLECT)
    elif kind == "defocus_0.6pct":
        r = max(1, int(round(0.006 * max(img.shape[:2]))))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)).astype(np.float32)
        f = cv2.filter2D(f, -1, k / k.sum())
    elif kind == "motion_blur_h":
        n = max(3, int(round(0.010 * max(img.shape[:2]))))
        f = cv2.filter2D(f, -1, np.full((1, n), 1.0 / n, np.float32))
    elif kind == "jpeg_q10":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 10])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif kind == "down_up_0.4":
        H, W = img.shape[:2]
        small = cv2.resize(img, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    elif kind == "noise_15_blur":
        f = cv2.GaussianBlur(f, (0, 0), 0.0012 * max(img.shape[:2]))
        f = f + np.random.default_rng(4).normal(0, 15, f.shape)
    elif kind == "vignette":
        H, W = img.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
        f = f * (1.0 - 0.45 * np.clip(r2 / 2.0, 0, 1))[..., None]
    elif kind == "shadow_band":
        H, W = img.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = (xx * 0.6 + yy * 0.8 - 0.5 * (0.6 * W + 0.8 * H)) / (0.12 * max(H, W))
        f = f * (1.0 - 0.5 * np.exp(-d * d))[..., None]
    elif kind == "rotate_2deg":
        H, W = img.shape[:2]
        R = cv2.getRotationMatrix2D((W / 2, H / 2), 2.0, 1.0)
        return cv2.warpAffine(img, R, (W, H), borderMode=cv2.BORDER_REFLECT)
    elif kind == "defocus_0.5pct":
        r = max(1, int(round(0.005 * max(img.shape[:2]))))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)).astype(np.float32)
        f = cv2.filter2D(f, -1, k / k.sum())
    elif kind == "motion_blur_v":
        n = max(3, int(round(0.012 * max(img.shape[:2]))))
        f = cv2.filter2D(f, -1, np.full((n, 1), 1.0 / n, np.float32))
    elif kind == "motion_blur_diag":
        n = max(3, int(round(0.009 * max(img.shape[:2]))))
        f = cv2.filter2D(f, -1, np.eye(n, dtype=np.float32) / n)
    elif kind == "blur_jpeg_q20":
        f = cv2.GaussianBlur(f, (0, 0), 0.001 * max(img.shape[:2]))
        ok, buf = cv2.imencode(".jpg", np.clip(f, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 20])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif kind == "down_up_0.33":
        H, W = img.shape[:2]
        small = cv2.resize(img, None, fx=0.33, fy=0.33, interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
    elif kind == "noise_25":
        f = f + np.random.default_rng(5).normal(0, 25, f.shape)
    elif kind == "contrast_0.4":
        f = 0.4 * f + 0.6 * f.mean()
    elif kind == "rotate_scale":
        H, W = img.shape[:2]
        R = cv2.getRotationMatrix2D((W / 2, H / 2), -1.5, 1.03)
        return cv2.warpAffine(img, R, (W, H), borderMode=cv2.BORDER_REFLECT)
    else:
        raise ValueError(kind)
    return np.clip(f, 0, 255).astype(np.uint8)


PERTURBATIONS = ["darker", "brighter", "low_contrast", "colour_cast", "blur", "noise", "jpeg_q30",
                 "half_res", "rotate_1.5deg"]
# used only by the fresh round (benchmark/run_benchmark.py --fresh), defined after the round-1 fixes
PERTURBATIONS_FRESH = ["blur_0.25pct", "defocus", "motion_blur", "noise_20", "gamma_dark", "warm_light",
                       "jpeg_q15", "rotate_-2.5deg"]
# used only by round 4 (--round r4), defined after the confidence band was added
PERTURBATIONS_R4 = ["defocus_0.6pct", "motion_blur_h", "jpeg_q10", "down_up_0.4", "noise_15_blur", "vignette",
                    "shadow_band", "rotate_2deg"]
# used only by round 5 (--round r5), defined after the round-4 follow-ups (directional blur, appearance band)
PERTURBATIONS_R5 = ["defocus_0.5pct", "motion_blur_v", "motion_blur_diag", "blur_jpeg_q20", "down_up_0.33",
                    "noise_25", "contrast_0.4", "rotate_scale"]


# ----------------------------------------------------------------------------- synthetic scenes
SW, SH = 1400, 1000


def _poly_circle(c, r, n=72):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)


def _poly_hex(c, r, rot):
    a = np.deg2rad(rot) + np.arange(6) * np.pi / 3
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)


def _apply(Hm, pts):
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ Hm.T
    return p[:, :2] / p[:, 2:3]


def synthetic_layout(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    x0, y0 = rng.uniform(180, 260), rng.uniform(140, 200)
    x1, y1 = rng.uniform(1140, 1220), rng.uniform(800, 860)
    plate = np.float32([[x0, y0 + rng.uniform(-20, 20)], [x1, y0 + rng.uniform(-20, 20)],
                        [x1 + rng.uniform(-20, 20), y1], [x0 + rng.uniform(-20, 20), y1]])
    rw = rng.uniform(34, 42)
    cols, rows = 3, 2
    units = []
    for j in range(rows):
        for i in range(cols):
            cx = x0 + (i + 0.5) * (x1 - x0) / cols + rng.uniform(-40, 40)
            cy = y0 + (j + 0.5) * (y1 - y0) / rows + rng.uniform(-40, 40)
            units.append({"c": (float(cx), float(cy)), "rw": float(rw), "rn": float(0.6 * rw),
                          "rot_cad": float(rng.uniform(0, 60))})
    return {"plate": plate, "units": units, "seed": seed}


def _render(layout, Hm, colours, mods, rng, photo: bool):
    img = np.empty((SH, SW, 3), np.float32)
    img[:] = colours["bg"]
    if photo:
        tex = cv2.GaussianBlur(rng.normal(0, 1, (SH, SW)).astype(np.float32), (0, 0), 4)
        img += 35 * tex[..., None] / (tex.std() + 1e-6)
    canvas = img.copy()
    plate = _apply(Hm, layout["plate"]).round().astype(np.int32)
    cv2.fillPoly(canvas, [plate], colours["plate"], cv2.LINE_AA)
    cv2.polylines(canvas, [plate], True, colours["edge"], 2, cv2.LINE_AA)
    for k, u in enumerate(layout["units"]):
        mod = mods.get(k, {})
        if mod.get("remove"):
            continue
        c = (u["c"][0] + mod.get("dx", 0.0), u["c"][1] + mod.get("dy", 0.0))
        fw = mod.get("scale", 1.0)
        fn = fw * mod.get("nut_scale", 1.0)
        rot = (rng.uniform(0, 60) if photo else u["rot_cad"])
        w = _apply(Hm, _poly_circle(c, u["rw"] * fw)).round().astype(np.int32)
        n = _apply(Hm, _poly_hex(c, u["rn"] * fn, rot)).round().astype(np.int32)
        cv2.fillPoly(canvas, [w], colours["washer"], cv2.LINE_AA)
        cv2.polylines(canvas, [w], True, colours["edge"], 2, cv2.LINE_AA)
        if photo:   # shading on the washer and a chamfer circle on the nut, as on real fasteners
            ci = _apply(Hm, _poly_circle(c, u["rw"] * fw * 0.8)).round().astype(np.int32)
            cv2.polylines(canvas, [ci], True, [v * 0.9 for v in colours["washer"]], 1, cv2.LINE_AA)
        cv2.fillPoly(canvas, [n], colours["nut"], cv2.LINE_AA)
        cv2.polylines(canvas, [n], True, colours["edge"], 2, cv2.LINE_AA)
        if photo:
            # chamfer circle at about 0.9 x across-flats, as on ISO 4032 hex nuts
            ch = _apply(Hm, _poly_circle(c, u["rn"] * fn * 0.78)).round().astype(np.int32)
            cv2.polylines(canvas, [ch], True, [v * 1.1 for v in colours["nut"]], 1, cv2.LINE_AA)
    img = canvas
    if photo:
        yy, xx = np.mgrid[0:SH, 0:SW].astype(np.float32)
        light = 0.85 + 0.3 * (xx / SW) * (1 - 0.5 * yy / SH)
        img = img * light[..., None]
        img = img + rng.normal(0, 5, img.shape)
        img = cv2.GaussianBlur(img, (0, 0), 1.0)
    return np.clip(img, 0, 255).astype(np.uint8)


def _label_mask(layout):
    m = np.zeros((SH, SW), np.uint8)
    cv2.fillPoly(m, [layout["plate"].round().astype(np.int32)], 1)
    n = len(layout["units"])
    for k, u in enumerate(layout["units"]):
        cv2.fillPoly(m, [_poly_circle(u["c"], u["rw"]).round().astype(np.int32)], 2 + k)
    for k, u in enumerate(layout["units"]):
        cv2.fillPoly(m, [_poly_hex(u["c"], u["rn"], u["rot_cad"]).round().astype(np.int32)], 2 + n + k)
    return m


def synthetic_scene(out_dir: str, seed: int, kind: str) -> dict:
    """Write CAD / mask / JSON / photo for one scene and return the expected outcome.

    kind: none, remove, move_small, move_large, resize_0.80, resize_1.20, nut_0.80
    """
    os.makedirs(out_dir, exist_ok=True)
    layout = synthetic_layout(seed)
    rng = np.random.default_rng(1000 + seed)
    n = len(layout["units"])
    washer = {k: 2 + k for k in range(n)}
    nut = {k: 2 + n + k for k in range(n)}

    # global camera difference between render and photo: similarity + slight tilt
    a = np.deg2rad(rng.uniform(-1.5, 1.5))
    sc = rng.uniform(0.97, 1.03)
    tx, ty = rng.uniform(-20, 20), rng.uniform(-20, 20)
    cx, cy = SW / 2, SH / 2
    S = np.array([[sc * np.cos(a), -sc * np.sin(a), 0], [sc * np.sin(a), sc * np.cos(a), 0], [0, 0, 1]])
    T = np.array([[1, 0, cx + tx], [0, 1, cy + ty], [0, 0, 1]]) @ S @ np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
    K = np.array([[1, 0, 0], [0, 1, 0], [rng.uniform(-1.5e-5, 1.5e-5), rng.uniform(-1.5e-5, 1.5e-5), 1]])
    Hm = T @ K

    k = int(rng.integers(0, n))
    u = layout["units"][k]
    D = 2 * u["rw"]
    mods: Dict[int, dict] = {}
    expect_absent, expect_place = set(), {}
    applied = {}
    if kind == "remove":
        mods[k] = {"remove": True}
        expect_absent = {washer[k], nut[k]}
    elif kind.startswith("move"):
        dist = (0.30 if kind == "move_small" else 0.60) * D
        others = [q["c"] for j, q in enumerate(layout["units"]) if j != k]
        best = None
        for ang in rng.permutation(np.arange(0, 360, 30)):
            dx, dy = dist * np.cos(np.deg2rad(ang)), dist * np.sin(np.deg2rad(ang))
            c = (u["c"][0] + dx, u["c"][1] + dy)
            if min(np.hypot(c[0] - o[0], c[1] - o[1]) for o in others) > 2.6 * u["rw"] and \
                    cv2.pointPolygonTest(layout["plate"], c, True) > 1.3 * u["rw"]:
                best = (dx, dy)
                break
        if best is None:
            best = (dist, 0.0)
        mods[k] = {"dx": best[0], "dy": best[1]}
        applied = {"offset_cad_px": [round(best[0], 1), round(best[1], 1)], "offset_rel_washer": round(dist / D, 2)}
        expect_place = {washer[k]: "MISPLACED", nut[k]: "MISPLACED"}
    elif kind.startswith("resize"):
        f = float(kind.split("_")[1])
        mods[k] = {"scale": f}
        applied = {"size_ratio": f}
        expect_place = {washer[k]: "WRONG_SIZE", nut[k]: "WRONG_SIZE"}
    elif kind.startswith("nut"):
        f = float(kind.split("_")[1])
        mods[k] = {"nut_scale": f}
        applied = {"size_ratio": f}
        expect_place = {nut[k]: "WRONG_SIZE"}
    elif kind != "none":
        raise ValueError(kind)

    cad_cols = {"bg": (0, 0, 0), "plate": (110, 85, 60), "washer": (140, 140, 140), "nut": (105, 105, 105),
                "edge": (40, 40, 40)}
    ph_cols = {"bg": (120, 140, 160), "plate": (90, 96, 102), "washer": (190, 190, 186), "nut": (165, 165, 160),
               "edge": (70, 70, 70)}
    cad = _render(layout, np.eye(3), cad_cols, {}, rng, photo=False)
    photo = _render(layout, Hm, ph_cols, mods, rng, photo=True)
    paths = {k2: os.path.join(out_dir, f"{k2}.png") for k2 in ("real", "cad", "mask")}
    imwrite(paths["real"], photo)
    imwrite(paths["cad"], cad)
    imwrite(paths["mask"], _label_mask(layout))
    parts = [{"Name": "plate", "StencilValue": 1}]
    parts += [{"Name": f"washer_{j + 1}", "StencilValue": washer[j]} for j in range(n)]
    parts += [{"Name": f"hex_nut_{j + 1}", "StencilValue": nut[j]} for j in range(n)]
    paths["json"] = os.path.join(out_dir, "parts.json")
    with open(paths["json"], "w", encoding="utf-8") as fh:
        json.dump({"mask.png": parts}, fh)
    return {"paths": paths, "expect_absent": sorted(expect_absent), "expect_placement": expect_place,
            "modified": sorted(set(expect_absent) | set(expect_place)), "applied": applied}
