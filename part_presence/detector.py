"""Part presence check: is each part from the CAD model visible in the real photo?

Pipeline (per real image)
  1. Load the photo, the CAD render, the label mask and the part list.
  2. Clean the mask (renderers leave stray anti-aliasing pixels) and build,
     for each part, the outline it draws on top of whatever is behind it.
  3. Align the CAD view to the photo with a similarity transform fitted by
     oriented chamfer matching (outline points onto photo edges).
  4. Cue A, outline evidence: for each part, the fraction of its outline
     where the photo has an edge of matching orientation that peaks on the
     outline itself. A small shift and rotation search absorbs residual
     misalignment and nuts that are turned differently from the model.
  5. Cue B, sibling appearance: copies of the same part type that are
     really there look alike in the photo. A copy whose colour or texture
     stands out from its confidently detected siblings is suspect.
  6. Decision:
       outline score < outline_threshold                 -> ABSENT
       sibling outlier (z > appearance_z) and outline
       evidence is not overwhelming                      -> ABSENT
       otherwise                                         -> PRESENT
     Parts with no usable pixels in the CAD mask for this view are
     NOT_VISIBLE: a single photo cannot confirm them either way.
  7. Confidence: an outline score is a fraction of outline points, so it is
     measured with sampling error. Neighbouring points are not independent:
     the edge tolerance and the photo's blur make them agree over a few px,
     so a blurred photo has fewer independent samples per outline and a
     wider error. A decision whose score lies within band_k standard errors
     of the threshold (and at least `margin`) is reported as low confidence.
     The blur used here is the worst over edge orientations, so one-directional
     blur (camera shake) widens the error too. An appearance z within
     appearance_band of its limit, on either side, is low confidence as well.
"""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field, replace
from typing import Dict, List, Tuple

import cv2
import numpy as np

from .appearance import region_features, sibling_outlier_scores
from .edges import color_gradient, estimate_blur, oriented_edge_stack
from .io_utils import Part, check_mask_against_parts, imread_bgr, load_part_map, read_label_mask
from .masks import PartGeometry, clean_masks, geometry_from_masks, warp_masks
from .outline import pose_search
from .placement import CANNOT_JUDGE, MISPLACED, OK, WRONG_SIZE, check_placement
from .registration import estimate_similarity, to_full_res, warp_image

PRESENT = "PRESENT"
ABSENT = "ABSENT"
NOT_VISIBLE = "NOT_VISIBLE"


@dataclass
class Config:
    work_max_dim: int = 1800         # processing resolution (longest side, px)
    n_bins: int = 8                  # orientation bins for edge matching
    edge_tol_px: int = 2             # positional tolerance of an edge hit (working px)
    ridge_offset: float = 0.12       # "beside the outline" samples, as a fraction of part diameter
    ridge_ratio: float = 1.0         # outline edge must be >= this x the strongest side sample
    ridge_min_px: float = 4.0        # side samples at least this far from the outline (working px)
    blur_adapt: bool = True          # blurred photo: side samples at least 2 + blur_ridge_k x blur sigma away
    blur_ridge_k: float = 1.5
    outline_threshold: float = 0.30  # cue A: minimum outline score for PRESENT
    outline_strong: float = 0.70     # cue A this high overrides an appearance outlier
    appearance_z: float = 3.0        # cue B: robust z-score that marks a sibling outlier
    margin: float = 0.08             # outline scores within this of the threshold are low confidence...
    band_k: float = 1.5              # ...or within this many standard errors of it (step 7 above)
    appearance_band: float = 1.0     # appearance z within this of appearance_z is low confidence (both sides)
    free_rotation_max_size: float = 0.08  # parts smaller than this (fraction of image) may be turned...
    free_rotation_min_symmetry: float = 0.75  # ...if they look alike when turned 30 deg (nuts, bolt heads)
    small_part_rotation_deg: float = 10.0  # rotation slack for other small parts (perspective differences)
    register: bool = True
    min_alignment_score: float = 0.5 # below this the CAD outlines do not sit on photo edges: wrong CAD for this photo
    # Problem 2 prototype: placement and size check (see placement.py)
    check_placement: bool = True
    position_tol: float = 0.15       # max offset from the CAD position, as a fraction of part size
    size_tol: float = 0.08           # max relative size difference (to siblings, else to the CAD part)
    size_tol_px: float = 2.0         # ...but at least this many working px on the part's radius
    size_gain: float = 0.05          # outside tolerance, the outline must fit this much better than inside
    size_tol_max_uncertainty: float = 0.12  # sizes are judged only if the photo measures them this well
    size_range: tuple = (0.75, 1.30) # sizes searched, relative to the CAD part
    local_radius: float = 0.25       # offset search radius for present parts (x part size)
    relocate_radius: float = 1.2     # search radius for a part not at its CAD position (x part size)
    relocate_threshold: float = 0.50 # outline score needed to accept a part found away from its position
    relocate_gain: float = 0.15      # a weakly present part moves to a match that scores this much higher
    residual_floor: float = 0.02     # lower bound on the per-part residual spread (x part size)


@dataclass
class PartResult:
    name: str
    value: int
    status: str
    confidence: str
    reason: str = ""
    outline_score: float | None = None    # cue A
    score_se: float | None = None         # standard error of the outline score in this photo
    appearance_z: float | None = None     # cue B (None = no comparable siblings)
    appearance_peers: list | None = None
    visible_px_full: int = 0
    raw_px_full: int = 0
    n_outline_pts: int = 0
    shift_px: tuple | None = None         # best local (dx, dy) after global alignment, full-res px
    rotation_deg: float | None = None     # best in-plane rotation found for the outline
    bbox_full: tuple | None = None        # x0, y0, x1, y1 in the photo, full-res px
    # Problem 2 prototype (None = not checked)
    placement: str | None = None          # OK / MISPLACED / WRONG_SIZE
    placement_reason: str = ""
    placement_score: float | None = None
    offset_px: tuple | None = None        # (dx, dy) from the CAD position after alignment, full-res px
    offset_rel: float | None = None       # |offset| / part size
    size_ratio: float | None = None       # measured size / CAD size
    size_gain: float | None = None        # outline score at that size minus score at CAD size
    placement_uncertainty: float | None = None  # 99 % location uncertainty in this photo (x part size)
    found_offset_px: tuple | None = None  # where the outline was found, relative to its CAD position (full-res px)
    found_scale: float | None = None      # measured size relative to the CAD outline


@dataclass
class ImageResult:
    real_path: str
    cad_path: str
    mask_path: str
    json_path: str
    registration: dict
    parts: List[PartResult] = field(default_factory=list)
    input_check: dict = field(default_factory=dict)

    def summary(self) -> dict:
        s = {PRESENT: 0, ABSENT: 0, NOT_VISIBLE: 0}
        for p in self.parts:
            s[p.status] += 1
        return s

    def placement_summary(self) -> dict:
        s = {OK: 0, MISPLACED: 0, WRONG_SIZE: 0, CANNOT_JUDGE: 0}
        for p in self.parts:
            if p.placement in s:
                s[p.placement] += 1
        return s

    def to_dict(self) -> dict:
        d = asdict(self)
        d["summary"] = self.summary()
        d["placement_summary"] = self.placement_summary()
        return d


@dataclass
class DetectionContext:
    """Intermediate data a caller may want after detection (e.g. for drawing)."""
    real: np.ndarray            # photo, full resolution
    cad_aligned: np.ndarray     # CAD render warped onto the photo, full resolution
    scale: float                # working scale = working px / full-res px
    geoms: Dict[int, PartGeometry]

    @property
    def work_size(self) -> Tuple[int, int]:
        H, W = self.real.shape[:2]
        return int(round(W * self.scale)), int(round(H * self.scale))


class PresenceDetector:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()

    # ------------------------------------------------------------------ setup
    @staticmethod
    def load(real_path, cad_path, mask_path, json_path):
        real = imread_bgr(real_path)
        cad = imread_bgr(cad_path)
        labels = read_label_mask(mask_path)
        parts = load_part_map(json_path)
        H, W = real.shape[:2]
        check = check_mask_against_parts(labels, parts)
        for name, shape in (("CAD image", cad.shape[:2]), ("mask", labels.shape)):
            if shape != (H, W):
                if abs(shape[1] / shape[0] - W / H) > 0.01 * (W / H):
                    msg = (f"{name} aspect ratio {shape[1]}x{shape[0]} differs from the photo {W}x{H}; "
                           "it is stretched to fit, which only works if both show the same view")
                    warnings.warn(msg)
                    check.setdefault("warnings", []).append(msg)
                check.setdefault("resized", []).append(name)
        if cad.shape[:2] != (H, W):
            cad = cv2.resize(cad, (W, H), interpolation=cv2.INTER_AREA)
        if labels.shape != (H, W):
            labels = cv2.resize(labels.astype(np.float32), (W, H),
                                interpolation=cv2.INTER_NEAREST).astype(np.int32)
        return real, cad, labels, parts, check

    # ------------------------------------------------------------------- main
    def run(self, real_path, cad_path, mask_path, json_path) -> ImageResult:
        return self.detect(real_path, cad_path, mask_path, json_path)[0]

    def detect(self, real_path, cad_path, mask_path, json_path) -> Tuple[ImageResult, DetectionContext]:
        cfg = self.cfg
        real, cad, labels, parts, check = self.load(real_path, cad_path, mask_path, json_path)
        H, W = real.shape[:2]
        s = min(1.0, cfg.work_max_dim / max(H, W))   # never upsample
        wh, ww = int(round(H * s)), int(round(W * s))
        real_w = cv2.resize(real, (ww, wh), interpolation=cv2.INTER_AREA)
        mag, theta = color_gradient(real_w)
        blur, blur_worst = estimate_blur(real_w, directional=True)
        if cfg.blur_adapt:
            # a blurred edge is spread over several px: sample "beside the outline" clear of it
            cfg = replace(cfg, ridge_min_px=max(cfg.ridge_min_px, 2.0 + cfg.blur_ridge_k * blur))
        stack = oriented_edge_stack(mag, theta, cfg.n_bins, cfg.edge_tol_px)

        # clean the mask once at full resolution; outlines at working resolution
        masks, raw = clean_masks(labels, parts, s, (wh, ww))
        del labels
        geoms, label_work = geometry_from_masks(parts, masks, raw, (wh, ww))
        tau = self._edge_threshold(mag, label_work)

        # global CAD -> photo alignment
        reg = {"method": "disabled"}
        if cfg.register:
            M_w, reg = estimate_similarity(geoms, mag, theta, tau, cfg.n_bins, fine_stack=stack)
            if reg["method"].startswith("oriented"):
                M_full = to_full_res(M_w, s)
                cad = warp_image(cad, M_full, real.shape)
                reg["matrix_full_res"] = np.round(M_full, 5).tolist()
                geoms, label_work = geometry_from_masks(parts, warp_masks(masks, M_w, (wh, ww)), raw, (wh, ww))
                tau = self._edge_threshold(mag, label_work)
        reg["edge_threshold"] = round(tau, 3)
        reg["blur_px"] = round(blur, 2)
        reg["blur_worst_direction_px"] = round(blur_worst, 2)
        reg["ridge_min_px"] = round(cfg.ridge_min_px, 2)

        # cue A: outline evidence
        evidence = {p.value: self._outline_evidence(geoms.get(p.value), stack, tau, cfg) for p in parts}

        # cue B: appearance against sibling copies that passed cue A
        lab = cv2.cvtColor(real_w, cv2.COLOR_BGR2LAB).astype(np.float32)
        feats, names, areas = {}, {}, {}
        for p in parts:
            ev = evidence[p.value]
            if ev is None or ev["score"] < cfg.outline_threshold:
                continue
            g = geoms[p.value]
            f = region_features(lab, mag, tau, g.mask, ev["shift"], g.diameter)
            if f is not None:
                feats[p.value], names[p.value], areas[p.value] = f, p.name, g.area
        appearance = sibling_outlier_scores(feats, names, areas, cfg.appearance_z)

        results = [self._decide(p, geoms.get(p.value), evidence[p.value], appearance.get(p.value), s, blur_worst)
                   for p in parts]
        fit = reg.get("aligned_score", reg.get("identity_score"))
        if fit is not None and fit < cfg.min_alignment_score:
            msg = (f"the CAD outlines match the photo's edges poorly (alignment score {fit:.2f}, expected "
                   f">= {cfg.min_alignment_score}): this CAD render, mask or JSON is probably not of this photo's "
                   "part or viewpoint, so every decision is low confidence")
            warnings.warn(msg)
            check.setdefault("warnings", []).append(msg)
            for r in results:
                if r.status != NOT_VISIBLE:
                    r.confidence = "low"
                    r.reason += "; CAD view does not match this photo"
        if cfg.check_placement:
            sharp = oriented_edge_stack(mag, theta, cfg.n_bins, 1)   # for measuring, not for finding
            reg["placement"] = check_placement(results, geoms, evidence, stack, sharp, tau, cfg, s, label_work,
                                               lab, mag, feats, names, areas)
        result = ImageResult(real_path, cad_path, mask_path, json_path, reg, results, check)
        return result, DetectionContext(real=real, cad_aligned=cad, scale=s, geoms=geoms)

    @staticmethod
    def _edge_threshold(mag, label_work):
        """An edge must clearly exceed the noise on the (mostly flat) part surfaces."""
        obj = cv2.dilate((label_work > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        noise = float(np.median(mag[obj])) if obj.any() else float(np.median(mag))
        return max(3.0 * noise, 6.0)

    # --------------------------------------------------------- cue A per part
    def _outline_evidence(self, g: PartGeometry | None, stack, tau, cfg: Config | None = None):
        if g is None or not g.visible or g.points is None or len(g.points) < 12:
            return None
        cfg = cfg or self.cfg
        nb, wh, ww = stack.shape
        D = g.diameter
        # a nut or washer may sit at any angle on its bolt, so compact, roughly
        # round/hexagonal parts are matched over +/-30 deg; anything else (large
        # parts, side-on or elongated parts) only gets a small nudge, so clutter
        # does not get extra chances to fit its outline
        small = D < cfg.free_rotation_max_size * max(wh, ww)
        if small and g.rot_similarity >= cfg.free_rotation_min_symmetry:
            r, step = 30.0, 5.0                      # nut / bolt head: any angle on its thread
        elif small:
            r, step = cfg.small_part_rotation_deg, 2.5   # perspective slack only
        else:
            r, step = 2.0, 1.0                       # large part: global alignment did the work
        rots = np.deg2rad(np.arange(-r, r + 1e-6, step)).astype(np.float32)
        dmax = int(np.clip(round(0.04 * D), 2, 6))
        sh = np.arange(-dmax, dmax + 1)
        DX, DY = [a.ravel() for a in np.meshgrid(sh, sh)]
        return pose_search(g, stack, tau, ridge_ratio=cfg.ridge_ratio, ridge_offset=cfg.ridge_offset,
                           rots=rots, scales=(1.0,), DX=DX, DY=DY, ridge_min_px=cfg.ridge_min_px)

    # ------------------------------------------------------------- decision
    def score_se(self, score: float, n_points: int, blur_px: float = 0.0) -> float:
        """Standard error of an outline score: a fraction of n_points outline points, of which only
        one in (edge window + 2 x blur sigma) px is independent of its neighbours."""
        corr = 2 * self.cfg.edge_tol_px + 1 + 2.0 * blur_px
        n_eff = max(4.0, n_points / corr)
        return float(np.sqrt(max(score * (1.0 - score), 0.05) / n_eff))

    def _decide(self, p: Part, g: PartGeometry | None, ev, app, s, blur_px: float = 0.0) -> PartResult:
        cfg = self.cfg
        if ev is None:
            raw = 0 if g is None else g.raw_pixels
            reason = ("not in the CAD mask for this view" if raw == 0 else
                      "only stray pixels in the CAD mask (hidden or too small to judge in this view)")
            return PartResult(p.name, p.value, NOT_VISIBLE, "n/a", reason=reason, raw_px_full=raw)

        e = ev["score"]
        z = app["outlier_score"] if app and app.get("available") else None
        se = self.score_se(e, len(g.points), blur_px)
        band = max(cfg.margin, cfg.band_k * se)
        if e < cfg.outline_threshold:
            status, reason = ABSENT, "expected outline not found in the photo"
            conf = "high" if e < cfg.outline_threshold - band else "low"
        elif z is not None and z > cfg.appearance_z and e < cfg.outline_strong:
            status = ABSENT
            reason = (f"edges near the outline, but the region does not look like the other copies "
                      f"of this part ({app['worst_feature']} differs, z={z:.1f})")
            conf = "high" if z > cfg.appearance_z + cfg.appearance_band else "low"
        else:
            status, reason = PRESENT, "outline found in the photo"
            conf = "high" if e >= cfg.outline_threshold + band else "low"
            if z is not None:
                if z > cfg.appearance_z:
                    reason += f"; looks different from its siblings (z={z:.1f})"
                    conf = "low"
                elif z > cfg.appearance_z - cfg.appearance_band:
                    reason += f"; appearance close to the sibling-outlier limit (z={z:.1f})"
                    conf = "low"
                else:
                    reason += "; appearance consistent with its siblings"

        inv = 1.0 / s
        if g.area * inv * inv < 2500 and conf == "high":
            conf = "low"
            reason += "; small in this view"
        return PartResult(
            name=p.name, value=p.value, status=status, confidence=conf, reason=reason,
            outline_score=round(e, 3), score_se=round(se, 3), appearance_z=None if z is None else round(z, 2),
            appearance_peers=app.get("peers") if app else None,
            visible_px_full=int(round(g.area * inv * inv)), raw_px_full=g.raw_pixels,
            n_outline_pts=int(len(g.points)),
            shift_px=(round(ev["shift"][0] * inv, 1), round(ev["shift"][1] * inv, 1)),
            rotation_deg=round(float(np.rad2deg(ev["rot"])), 1),
            bbox_full=tuple(int(round(v * inv)) for v in g.bbox))
