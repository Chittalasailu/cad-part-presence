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
   together. Each part's expected position is predicted from the OTHER
   measured parts (leave-one-out, its own family left out too), with one of
   three drift models: similarity, full affine (follows the shear of a
   perspective view) or local (distance-weighted median of neighbours'
   shifts). Per part type the model with the smallest leave-one-out error
   is used (cross-validation). Leaving the part out matters: four parts
   fitted by a 4-parameter model leave almost no residual, which would fake
   certainty. The verdict uses the smallest residual over the three models
   (a part that really moved is off under all of them).
   A part mounted on another measured small part (a nut on its washer) is
   checked against that part instead: they are concentric in the CAD model.
   A nut whose washer is misplaced is misplaced with it.
   How precisely a part can be located depends on its type (a flat washer
   ring fits sharply; a nut with a bolt tip and an arbitrary turn does not),
   so the uncertainty is estimated per part type (and per mounted type),
   from three or more copies: residual distances of correctly placed parts
   follow a Rayleigh law, so 99 % lie within 2.578 x their median (or 1.823
   x their 75th percentile, whichever is larger, to guard against heavy
   tails). A type with fewer than three measured copies cannot be judged.

3. Size. A wrong part (an M8 nut where an M10 belongs) is smaller or larger
   than its sibling copies, so each part's measured size is compared with the
   median size of its siblings (same part type, similar visible area), which
   also cancels a common bias such as perspective or edge thickness. The
   spread of those deviations, per part type, gives the size uncertainty
   (3 x 1.4826 x their median absolute value). Types whose sizes scatter
   (concentric edges such as a nut's chamfer circle or washer rim make the
   size fit jump) are not size-judged, and neither are types whose location
   cannot be judged: both come from the same outline-to-photo fit.

4. Decide, per part:
     size uncertainty small and the size is outside tolerance, and the outline
     fits clearly better (size_gain) there than at any size within tolerance
                                                        -> WRONG_SIZE
     location uncertainty small and the residual offset
     is above position_tol x part size                  -> MISPLACED
     both measurable and within tolerance               -> OK
     otherwise                                          -> CANNOT_JUDGE
   On the supplied photos the washers can be judged in some photos, the nuts
   in none (their CAD renders are not from the photo's exact viewpoint and
   the real nuts show bolt tips), so for those the prototype says
   CANNOT_JUDGE instead of guessing.

5. A part that is absent at its CAD position, or only weakly matched there,
   is searched for over a wider area (relocate_radius x part size), but only
   when location verdicts are possible for its type in this photo. A confident match that does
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
    kw = dict(ridge_ratio=cfg.ridge_ratio, ridge_offset=cfg.ridge_offset, ridge_min_px=cfg.ridge_min_px)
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


def _rayleigh99(r) -> float:
    """99 % radius of Rayleigh-distributed distances, robust to a heavy tail."""
    r = np.asarray(r, float)
    return max(2.578 * float(np.median(r)), 1.823 * float(np.percentile(r, 75)))


def _predict(kind: str, src: np.ndarray, dst: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Position of CAD point q (2,) in the photo, predicted from point pairs src -> dst with a drift model.

    partial: similarity (least median of squares); affine: full affine (least median of squares), which
    also follows the shear of a perspective view; local: distance-weighted median of the neighbours'
    shifts, which follows any smooth drift. With fewer than 3 pairs: median shift.
    """
    n = len(src)
    if n == 0:
        return q
    sh = dst - src
    if n < 3:
        return q + np.median(sh, 0)
    if kind == "local":
        w = 1.0 / (np.hypot(*(src - q).T) + 1.0) ** 2
        out = []
        for k in range(2):
            o = np.argsort(sh[:, k])
            cw = np.cumsum(w[o])
            out.append(sh[o[min(np.searchsorted(cw, cw[-1] / 2), n - 1)], k])
        return q + np.float32(out)
    if kind == "affine" and n >= 5:
        M, _ = cv2.estimateAffine2D(src, dst, method=cv2.LMEDS)
    else:
        M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if M is None:
        return q + np.median(sh, 0)
    return M[:, :2] @ q + M[:, 2]


DRIFT_MODELS = ("partial", "affine", "local")


def _family(v, geoms) -> set:
    return {v, *geoms[v].parents, *geoms[v].children}


def _loo_residual(v, shift, meas: Dict[int, dict], geoms, kind: str = "partial") -> np.ndarray:
    """Measured minus predicted position of part v, predicted from the OTHER measured parts only.

    The part's own family (what it sits on, what sits on it) is left out too: a washer and its nut move
    together. The partial and local models use the part's sibling copies when there are at least three
    (same depth, same measurement behaviour), the affine model all other parts.
    """
    t, fam = part_type(geoms[v].part.name), _family(v, geoms)
    others = [u for u in meas if u not in fam]
    sibs = [u for u in others if part_type(geoms[u].part.name) == t]
    pool = sibs if (kind != "affine" and len(sibs) >= 3) else others
    src = np.float32([geoms[u].centroid for u in pool]).reshape(-1, 2)
    dst = src + np.float32([meas[u]["shift"] for u in pool]).reshape(-1, 2)
    c = np.float32(geoms[v].centroid)
    return (c + np.float32(shift)) - _predict(kind, src, dst, c)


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

    # 2. location: residuals and per-group uncertainty.
    # A part mounted on a measured small part (a nut on its washer) is checked against that part: the two
    # are concentric in the CAD model, so their offset needs no drift model. Every other part is checked
    # against the drift predicted from the other parts; the drift model (partial, affine or local) is
    # chosen per part type by its own leave-one-out error (cross-validation).
    M = _drift_model(meas, geoms)

    def anchor(v):
        ps = [p for p in geoms[v].parents if p in meas]
        return ps[0] if ps else None

    def group(v):
        t = part_type(geoms[v].part.name)
        a = anchor(v)
        return f"{t} (on its {part_type(geoms[a].part.name)})" if a is not None else t

    def mounted_residual(v, m):
        return np.float32(m["shift"]) - np.float32(meas[anchor(v)]["shift"])

    groups: Dict[str, list] = {}         # verdict groups: a type, or a type mounted on another type
    for v in meas:
        groups.setdefault(group(v), []).append(v)
    model_of: Dict[str, str] = {}
    loc_unc_g: Dict[str, Optional[float]] = {}
    # free-standing location: every measured copy of a type contributes, mounted or not
    for t in sorted({part_type(geoms[v].part.name) for v in meas}):
        members = [v for v in meas if part_type(geoms[v].part.name) == t]
        best = None
        for kind in DRIFT_MODELS:
            r_k = [float(np.hypot(*_loo_residual(v, meas[v]["shift"], meas, geoms, kind))) / geoms[v].diameter
                   for v in members]
            crit = _rayleigh99(r_k)
            if best is None or crit < best[0]:
                best = (crit, kind)
        model_of[t] = best[1] if len(members) >= 3 else "none (fewer than 3 copies)"
        loc_unc_g[t] = max(cfg.residual_floor, best[0]) if len(members) >= 3 else None
    # mounted location: offset from the part it sits on
    for gname, members in groups.items():
        if anchor(members[0]) is None:
            continue
        r_g = [float(np.hypot(*mounted_residual(v, meas[v]))) / geoms[v].diameter for v in members]
        model_of[gname] = "relative to the part it sits on"
        loc_unc_g[gname] = max(cfg.residual_floor, _rayleigh99(r_g)) if len(r_g) >= 3 else None

    def residual(v, m):
        """Residual used for the verdict: for a free part, the smallest over the drift models. A part
        that really moved is off under every model; one that a single model extrapolates badly (a
        corner part) is not, so this can only make the check more conservative."""
        if anchor(v) is not None:
            return mounted_residual(v, m)
        cands = [_loo_residual(v, m["shift"], meas, geoms, k) for k in DRIFT_MODELS]
        return min(cands, key=lambda r: float(np.hypot(*r)))

    def rel_offset(v, m):
        return float(np.hypot(*residual(v, m))) / geoms[v].diameter

    rel = {v: rel_offset(v, m) for v, m in meas.items()}

    def loc_unc(v) -> Optional[float]:
        return loc_unc_g.get(group(v))

    def loc_ok(v) -> bool:
        u = loc_unc(v)
        return u is not None and u <= cfg.position_tol

    # 3. size references and per-type uncertainty
    types = {v: part_type(geoms[v].part.name) for v in meas}
    refs = _size_references(meas, geoms)
    size_unc_t: Dict[str, Optional[float]] = {}
    for t in set(types.values()):
        d_t = [meas[v]["ratio"] / refs[v] - 1.0 for v in meas if types[v] == t and refs[v] is not None]
        size_unc_t[t] = max(cfg.residual_floor, 3.0 * 1.4826 * float(np.median(np.abs(d_t)))) if len(d_t) >= 3 else None

    def size_unc(v) -> Optional[float]:
        return size_unc_t.get(part_type(geoms[v].part.name))

    def size_ok(v) -> bool:
        # the size fit uses the same outline-to-photo match as the location fit: where the outlines of a
        # type do not sit reliably on the photo (location not judgeable), its size sweep is not trusted either
        u = size_unc(v)
        return loc_ok(v) and u is not None and u <= cfg.size_tol_max_uncertainty

    def resized(v, m, ref):
        tol = max(_size_tol(cfg, geoms[v]), size_unc(v) or 0.0)
        dev = m["ratio"] / ref - 1.0
        gain = _size_gain(m, ref, tol)
        return abs(dev) > tol and gain >= cfg.size_gain, dev, tol, gain

    # 4. parts absent or weakly matched at their CAD position: look nearby (only where location is
    # measurable). Parts that others sit on go first, so a nut can follow its relocated washer.
    order = sorted(results, key=lambda q: len([p for p in (geoms[q.value].parents if q.value in geoms else [])
                                               if p in geoms and small(geoms[p])]))
    for r in order:
        g, ev = geoms.get(r.value), evidence.get(r.value)
        if ev is None or g is None or not g.visible or not small(g) or not loc_ok(r.value):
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
        # away from where the CAD model and the other parts put it (a nut that moved with its washer counts)
        away = float(np.hypot(*_loo_residual(r.value, m["shift"], meas, geoms, "partial"))) / D
        sib_ref = refs.get(r.value) or _size_references({**meas, r.value: m}, geoms)[r.value]
        ref = sib_ref or 1.0
        if away <= cfg.position_tol and not (size_ok(r.value) and resized(r.value, m, ref)[0]):
            continue          # nothing convincing away from the CAD position or at another size
        meas[r.value] = m
        rel[r.value] = rel_offset(r.value, m)
        types[r.value] = part_type(g.part.name)
        refs[r.value] = sib_ref   # judge its size against its siblings, as decided above
        if r.status == ABSENT:
            r.status = PRESENT
            r.confidence = "high" if m["score"] >= cfg.relocate_threshold + cfg.margin else "low"
            r.reason = (f"not found at the CAD position and size, but found {away:.0%} of its size away "
                        f"at {m['ratio']:.0%} size (score {m['score']:.2f}): present, see placement")
        else:
            r.reason += f"; a much better match {away:.0%} of its size away (score {m['score']:.2f})"

    # 5. verdicts (parts that others sit on first, so a nut can inherit its washer's displacement)
    for v in sorted(meas, key=lambda u: anchor(u) is not None):
        m = meas[v]
        r, g = by_value[v], geoms[v]
        ref = refs.get(v)
        if ref is None:
            ref = 1.0                    # no siblings: compare with the CAD size
        wrong_size, dev, tol, gain = resized(v, m, ref)
        a = anchor(v)
        carried = a is not None and by_value[a].placement == MISPLACED
        res = _loo_residual(v, m["shift"], meas, geoms, "partial") if carried else residual(v, m)
        rel_v = float(np.hypot(*res)) / g.diameter if carried else rel.get(v, rel_offset(v, m))
        res_px = res * inv
        r.offset_px = (round(float(res_px[0]), 1), round(float(res_px[1]), 1))
        r.offset_rel = round(rel_v, 3)
        r.size_ratio = round(m["ratio"] / ref, 3)
        r.size_gain = round(gain, 3)
        r.placement_score = round(m["score"], 3)
        r.found_offset_px = (round(m["shift"][0] * inv, 1), round(m["shift"][1] * inv, 1))
        r.found_scale = round(m["ratio"], 3)
        lu, su, lok, sok = loc_unc(v), size_unc(v), loc_ok(v), size_ok(v)
        r.placement_uncertainty = None if lu is None else round(lu, 3)
        dist = float(np.hypot(*res_px))
        sib = "its siblings" if refs.get(v) is not None else "the CAD part"
        basis = (f"its {part_type(geoms[a].part.name)} #{a}" if a is not None
                 else "where the other parts predict")
        if sok and wrong_size:
            r.placement = WRONG_SIZE
            r.placement_reason = (f"size {1 + dev:.0%} of {sib} (tolerance +/-{tol:.0%}); its outline fits "
                                  f"{gain:.2f} better there than at any size within tolerance")
        elif carried:
            r.placement = MISPLACED
            r.placement_reason = (f"sits on #{a}, which is misplaced: {dist:.0f} px ({rel_v:.0%} of part size) "
                                  f"from where the other parts predict")
        elif lok and rel_v > cfg.position_tol:
            r.placement = MISPLACED
            r.placement_reason = (f"{dist:.0f} px ({rel_v:.0%} of part size) from {basis} "
                                  f"(tolerance {cfg.position_tol:.0%}, uncertainty +/-{lu:.0%})")
        elif lok and sok:
            r.placement = OK
            r.placement_reason = (f"offset {dist:.0f} px ({rel_v:.0%} of part size) from {basis}, size "
                                  f"{1 + dev:.0%} of {sib}: within tolerance")
        else:
            r.placement = CANNOT_JUDGE
            why = []
            if not lok:
                why.append(f"location uncertainty for {group(v)} parts " +
                           ("unknown (fewer than 3 measured copies)" if lu is None else f"+/-{lu:.0%} of part size") +
                           f" exceeds the {cfg.position_tol:.0%} tolerance")
            if not sok and lok:
                why.append("size uncertainty " + ("unknown (fewer than 3 measured copies)" if su is None
                                                  else f"+/-{su:.0%}") +
                           f" exceeds {cfg.size_tol_max_uncertainty:.0%}")
            r.placement_reason = "; ".join(why) + " in this photo"
    judged = sorted(gn for gn, u in loc_unc_g.items() if u is not None and u <= cfg.position_tol)
    known = [u for u in loc_unc_g.values() if u is not None]

    def size_u(gn):
        u = size_unc_t.get(gn.split(" (on its ")[0])
        return None if u is None else round(u, 3)

    by_type = {gn: {"parts": sum(group(v) == gn or (" (on its " not in gn and types.get(v) == gn) for v in meas),
                    "drift_model": model_of[gn],
                    "location_uncertainty": None if loc_unc_g[gn] is None else round(loc_unc_g[gn], 3),
                    "size_uncertainty": size_u(gn)}
               for gn in sorted(loc_unc_g)}
    return {"parts_measured": len(meas), "drift_model": np.round(M, 4).tolist(),
            "location_judgeable": bool(judged), "judged_types": judged,
            "location_uncertainty": round(min(known), 3) if known else None,
            "by_type": by_type, "position_tol": cfg.position_tol}
