"""Problem 2 prototype: is each present part where the CAD model puts it, and the right size?

This is the 2-D, single-photo version of the design in
docs/Problem2_Architecture.md (steps 5a.1 and 5b.3, with the CANNOT JUDGE
rule of step 6). It needs no camera calibration, so it measures in photo
pixels and in fractions of the part's own size, not in mm.

Steps, for every small part (large parts define the global alignment and
are the reference, so they are not measured against themselves):

1. Measure. Search the part's CAD outline around its CAD position for the
   best offset and a few sizes (on the tolerant edge map, wide basin), then
   sweep its size finely (on a sharp edge map, so a few percent matter).
   Offsets and sizes are plateau centres, so the edge tolerance does not
   bias them.

2. Location. A single photo of a 3-D assembly has perspective that the
   global 2-D similarity cannot absorb, so neighbouring parts drift
   together. A robust partial-affine fit (least median of squares, so a few
   displaced parts do not drag it) of CAD positions to measured positions
   captures that drift; each part's residual is what is left. The spread of
   the residuals gives the location uncertainty: residual distances of
   correctly placed parts follow a Rayleigh law, so 99 % of them lie within
   2.578 x their median (or 1.823 x their 75th percentile, whichever is
   larger, to guard against heavy tails).

3. Size. A wrong part (an M8 nut where an M10 belongs) is smaller or larger
   than its sibling copies, so each part's measured size is compared with the
   median size of its siblings (same part type, similar visible area), which
   also cancels a common bias such as perspective or edge thickness. The
   spread of those deviations gives the size uncertainty (3 x 1.4826 x their
   median absolute value). Parts without siblings are compared with the CAD
   size directly, and only if the siblings elsewhere show that sizes can be
   measured in this photo. Sizes are judged only where locations are: both
   come from the same outline-to-photo fit.

4. Decide, per part:
     size uncertainty small and the size is outside tolerance, and the outline
     fits clearly better (size_gain) there than at any size within tolerance
                                                        -> WRONG_SIZE
     location uncertainty small and the residual offset
     is above position_tol x part size                  -> MISPLACED
     both measurable and within tolerance               -> OK
     otherwise                                          -> CANNOT_JUDGE
   On the supplied photos both uncertainties are larger than the tolerances
   (their CAD renders are not from the photo's exact viewpoint), so the
   prototype says CANNOT_JUDGE instead of guessing.

5. A part that is absent at its CAD position, or only weakly matched there,
   is searched for over a wider area (relocate_radius x part size), but only
   when the photo supports location verdicts. A confident match that does
   not sit on another part and looks like the part's siblings means the part
   is present but misplaced (or the wrong size), not missing.
"""
from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np

from .appearance import part_type, region_features, sibling_outlier_scores
from .outline import pose_search

OK = "OK"
MISPLACED = "MISPLACED"
WRONG_SIZE = "WRONG_SIZE"
CANNOT_JUDGE = "CANNOT_JUDGE"


def _grid(radius: int, step: int = 1):
    sh = np.arange(-radius, radius + 1, step)
    DX, DY = np.meshgrid(sh, sh)
    return DX.ravel(), DY.ravel()


def _plateau_centre(sc: np.ndarray, tol: float = 0.01):
    i = int(np.argmax(sc))
    near = set(np.flatnonzero(sc >= sc[i] - tol).tolist())
    lo = hi = i
    while lo - 1 in near:
        lo -= 1
    while hi + 1 in near:
        hi += 1
    return i, lo, hi


def measure(g, stack, sharp, tau, cfg, rots, radius, step=1, coarse_scales=(0.85, 1.0, 1.15),
            max_points=400, center=(0.0, 0.0)) -> dict:
    """Joint position and size measurement of a part's outline (working px, size ratio to CAD)."""
    kw = dict(ridge_ratio=cfg.ridge_ratio, ridge_offset=cfg.ridge_offset)
    DX, DY = _grid(radius, step)
    b1 = pose_search(g, stack, tau, rots=rots, scales=coarse_scales, DX=DX, DY=DY, center=center,
                     max_points=max_points, plateau=0.01, **kw)
    scales = np.round(np.arange(cfg.size_range[0], cfg.size_range[1] + 1e-6, 0.025), 3)
    frots = np.float32(b1["rot"] + np.deg2rad([-2.5, 0.0, 2.5]))
    DX, DY = _grid(step + 2)
    per = [pose_search(g, sharp, tau, rots=frots, scales=(sc,), DX=DX, DY=DY, center=b1["shift"],
                       max_points=500, plateau=0.01, **kw) for sc in scales]
    sc = np.array([r["score"] for r in per])
    i, lo, hi = _plateau_centre(sc)
    j = int(round((lo + hi) / 2))
    return {"score": b1["score"], "shift": per[j]["shift"], "rot": per[j]["rot"],
            "ratio": float(scales[lo:hi + 1].mean()), "scales": scales, "fine_scores": sc}


def _size_tol(cfg, g) -> float:
    """Relative size tolerance; a 1-2 px edge offset is a large fraction of a small part."""
    return max(cfg.size_tol, cfg.size_tol_px / (0.5 * g.diameter))


def _size_gain(m, ref, tol) -> float:
    """How much better the best size fits than any size within tolerance of the reference size."""
    band = np.abs(m["scales"] / ref - 1.0) <= tol + 1e-9
    if not band.any():
        return float(m["fine_scores"].max())
    return max(0.0, float(m["fine_scores"].max() - m["fine_scores"][band].max()))


def _moved_mask(g, shift, ratio) -> np.ndarray:
    """The part's CAD mask scaled about its centroid and shifted (working px)."""
    cx, cy = g.centroid
    A = np.float32([[ratio, 0, (1 - ratio) * cx + shift[0]], [0, ratio, (1 - ratio) * cy + shift[1]]])
    H, W = g.mask.shape
    return cv2.warpAffine(g.mask.astype(np.uint8), A, (W, H), flags=cv2.INTER_NEAREST) > 0


def _sits_on_other_part(g, geoms, label_work, shift, scale) -> bool:
    """True if a relocated outline lands mostly on another small part (it matched a neighbour)."""
    H, W = label_work.shape
    cx, cy = g.centroid[0] + shift[0], g.centroid[1] + shift[1]
    r = max(2.0, 0.35 * g.diameter * scale)
    yy, xx = np.ogrid[:H, :W]
    vals = label_work[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r]
    if vals.size == 0:
        return True
    family = {g.part.value, *g.parents, *g.children}
    other = [v for v in np.unique(vals) if v and v not in family and geoms.get(int(v)) is not None
             and geoms[int(v)].diameter < 2.5 * g.diameter]
    return bool(np.isin(vals, other).mean() > 0.3) if other else False


def _drift_model(meas: Dict[int, dict], geoms) -> np.ndarray:
    """2x3 partial-affine map from CAD centroids to measured centroids (translation if too few parts)."""
    if len(meas) < 4:
        if not meas:
            return np.float32([[1, 0, 0], [0, 1, 0]])
        d = np.median(np.array([m["shift"] for m in meas.values()]), 0)
        return np.float32([[1, 0, d[0]], [0, 1, d[1]]])
    src = np.float32([geoms[v].centroid for v in meas])
    dst = src + np.float32([meas[v]["shift"] for v in meas])
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    return M.astype(np.float32) if M is not None else np.float32([[1, 0, 0], [0, 1, 0]])


def _residual(M, g, shift):
    c = np.float32(g.centroid)
    pred = M[:, :2] @ c + M[:, 2]
    return (c + np.float32(shift)) - pred


def _size_references(meas: Dict[int, dict], geoms) -> Dict[int, Optional[float]]:
    """Median measured size of each part's sibling copies (None if it has fewer than 2 siblings)."""
    out = {}
    for v in meas:
        t, a = part_type(geoms[v].part.name), geoms[v].area
        grp = [u for u in meas if part_type(geoms[u].part.name) == t and 0.5 <= geoms[u].area / max(a, 1) <= 2.0]
        out[v] = float(np.median([meas[u]["ratio"] for u in grp])) if len(grp) >= 3 else None
    return out


def check_placement(results, geoms, evidence, stack, sharp, tau, cfg, s, label_work, lab, mag,
                    feats: Dict[int, np.ndarray], names: Dict[int, str], areas: Dict[int, int]) -> dict:
    """Fill the placement fields of each PartResult in place; return the photo-level model."""
    from .detector import ABSENT, PRESENT   # local import: detector imports this module

    nb, wh, ww = stack.shape
    inv = 1.0 / s
    by_value = {r.value: r for r in results}

    def small(g):
        return g.diameter < cfg.free_rotation_max_size * max(wh, ww)

    # 1. measure present parts
    meas: Dict[int, dict] = {}
    for r in results:
        g, ev = geoms.get(r.value), evidence.get(r.value)
        if ev is None or g is None or not g.visible:
            continue
        if not small(g):
            r.placement_reason = "large part: it defines the global alignment, so it is the reference"
            continue
        if r.status != PRESENT:
            continue
        rots = np.float32(ev["rot"] + np.deg2rad([-5.0, 0.0, 5.0]))
        radius = max(3, int(round(cfg.local_radius * g.diameter)))
        meas[r.value] = measure(g, stack, sharp, tau, cfg, rots, radius, step=1 if radius <= 8 else 2)

    # 2. location drift and uncertainty
    M = _drift_model(meas, geoms)

    def rel_offset(v, m):
        return float(np.hypot(*_residual(M, geoms[v], m["shift"]))) / geoms[v].diameter

    rel = {v: rel_offset(v, m) for v, m in meas.items()}
    loc_unc = None
    if len(rel) >= 3:
        r_all = np.array(list(rel.values()))
        # Rayleigh: 99 % radius = 2.578 x median = 1.823 x 75th percentile; taking the larger guards
        # against heavy tails (outlines jumping to a neighbouring edge) while a few truly displaced
        # parts out of many still cannot inflate it
        loc_unc = max(cfg.residual_floor, 2.578 * float(np.median(r_all)), 1.823 * float(np.percentile(r_all, 75)))
    loc_ok = loc_unc is not None and loc_unc <= cfg.position_tol

    # 3. size references and uncertainty
    refs = _size_references(meas, geoms)
    devs = [meas[v]["ratio"] / refs[v] - 1.0 for v in meas if refs[v] is not None]
    size_unc = max(cfg.residual_floor, 3.0 * 1.4826 * float(np.median(np.abs(devs)))) if len(devs) >= 3 else None
    # the size fit uses the same outline-to-photo match as the location fit: if the outlines do not
    # sit on the photo (location not measurable), the size sweep is not trustworthy either; on real
    # fasteners it then jumps to a concentric edge (chamfer circle, washer rim) of a correct part
    size_ok = loc_ok and size_unc is not None and size_unc <= cfg.size_tol_max_uncertainty

    def resized(v, m, ref):
        tol = max(_size_tol(cfg, geoms[v]), size_unc or 0.0)
        dev = m["ratio"] / ref - 1.0
        gain = _size_gain(m, ref, tol)
        return abs(dev) > tol and gain >= cfg.size_gain, dev, tol, gain

    # 5. parts absent or weakly matched at their CAD position: look nearby (only if location is measurable)
    if loc_ok:
        for r in results:
            g, ev = geoms.get(r.value), evidence.get(r.value)
            if ev is None or g is None or not g.visible or not small(g):
                continue
            local = meas.get(r.value)
            weak = r.status == PRESENT and local is not None and local["score"] < cfg.relocate_threshold + cfg.margin
            if not (r.status == ABSENT or weak):
                continue
            D = g.diameter
            symmetric = g.rot_similarity >= cfg.free_rotation_min_symmetry
            span = 30.0 if symmetric else cfg.small_part_rotation_deg
            rots = np.float32(np.deg2rad(np.arange(-span, span + 1e-6, 10.0 if symmetric else 5.0)))
            m = measure(g, stack, sharp, tau, cfg, rots, int(round(cfg.relocate_radius * D)), step=2, max_points=250)
            if m["score"] < cfg.relocate_threshold:
                continue
            if weak and m["score"] < local["score"] + cfg.relocate_gain:
                continue          # the local match is about as good: keep it
            if _sits_on_other_part(g, geoms, label_work, m["shift"], m["ratio"]):
                continue
            f = region_features(lab, mag, tau, _moved_mask(g, m["shift"], m["ratio"]), (0, 0), D * m["ratio"])
            if f is not None:
                trial, nm, ar = dict(feats), dict(names), dict(areas)
                trial[r.value], nm[r.value], ar[r.value] = f, r.name, g.area
                app = sibling_outlier_scores(trial, nm, ar, cfg.appearance_z).get(r.value, {})
                if app.get("available") and app["outlier_score"] > cfg.appearance_z:
                    continue
            res = rel_offset(r.value, m)
            ref = refs.get(r.value) or _size_references({**meas, r.value: m}, geoms)[r.value] or 1.0
            if res <= cfg.position_tol and not (size_ok and resized(r.value, m, ref)[0]):
                continue          # nothing convincing away from the CAD position or at another size
            meas[r.value], rel[r.value] = m, res
            refs.setdefault(r.value, refs.get(r.value))
            if r.status == ABSENT:
                r.status = PRESENT
                r.confidence = "high" if m["score"] >= cfg.relocate_threshold + cfg.margin else "low"
                r.reason = (f"not found at the CAD position and size, but found {res:.0%} of its size away "
                            f"at {m['ratio']:.0%} size (score {m['score']:.2f}): present, see placement")
            else:
                r.reason += f"; a much better match {res:.0%} of its size away (score {m['score']:.2f})"

    # 4. verdicts
    for v, m in meas.items():
        r, g = by_value[v], geoms[v]
        ref = refs.get(v)
        if ref is None:
            ref = 1.0                    # no siblings: compare with the CAD size
        wrong_size, dev, tol, gain = resized(v, m, ref)
        res_px = _residual(M, g, m["shift"]) * inv
        r.offset_px = (round(float(res_px[0]), 1), round(float(res_px[1]), 1))
        r.offset_rel = round(rel[v], 3)
        r.size_ratio = round(m["ratio"] / ref, 3)
        r.size_gain = round(gain, 3)
        r.placement_score = round(m["score"], 3)
        r.found_offset_px = (round(m["shift"][0] * inv, 1), round(m["shift"][1] * inv, 1))
        r.found_scale = round(m["ratio"], 3)
        r.placement_uncertainty = None if loc_unc is None else round(loc_unc, 3)
        dist = float(np.hypot(*res_px))
        sib = "its siblings" if refs.get(v) is not None else "the CAD part"
        if size_ok and wrong_size:
            r.placement = WRONG_SIZE
            r.placement_reason = (f"size {1 + dev:.0%} of {sib} (tolerance +/-{tol:.0%}); its outline fits "
                                  f"{gain:.2f} better there than at any size within tolerance")
        elif loc_ok and rel[v] > cfg.position_tol:
            r.placement = MISPLACED
            r.placement_reason = (f"{dist:.0f} px ({rel[v]:.0%} of part size) from its CAD position "
                                  f"(tolerance {cfg.position_tol:.0%}, uncertainty +/-{loc_unc:.0%})")
        elif loc_ok and size_ok:
            r.placement = OK
            r.placement_reason = (f"offset {dist:.0f} px ({rel[v]:.0%} of part size), size {1 + dev:.0%} of {sib}: "
                                  f"within tolerance")
        else:
            r.placement = CANNOT_JUDGE
            why = []
            if not loc_ok:
                why.append("location uncertainty " + ("unknown (fewer than 3 measured parts)" if loc_unc is None
                                                      else f"+/-{loc_unc:.0%} of part size") +
                           f" exceeds the {cfg.position_tol:.0%} tolerance")
            if not size_ok and loc_ok:
                why.append("size uncertainty " + ("unknown (no part type with 3 measured copies)" if size_unc is None
                                                  else f"+/-{size_unc:.0%}") +
                           f" exceeds {cfg.size_tol_max_uncertainty:.0%}")
            elif not size_ok:
                why.append("so size is not judged either")
            r.placement_reason = "; ".join(why) + " in this photo (CAD view and photo viewpoint differ)"
    return {"parts_measured": len(meas), "drift_model": np.round(M, 4).tolist(),
            "location_uncertainty": None if loc_unc is None else round(loc_unc, 3), "location_judgeable": loc_ok,
            "size_uncertainty": None if size_unc is None else round(size_unc, 3), "size_judgeable": size_ok,
            "position_tol": cfg.position_tol}
