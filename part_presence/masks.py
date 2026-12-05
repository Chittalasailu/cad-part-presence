"""Mask cleaning and per-part geometry (outline points, normals, occlusion order).

Two stages:
  clean_masks()          full-resolution work, done once per image: remove
                         renderer speckle and bring each part's mask to the
                         working resolution.
  geometry_from_masks()  cheap, working resolution: outlines, normals,
                         occlusion order, symmetry. Re-run after the CAD view
                         has been aligned to the photo (see warp_masks()).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import cv2
import numpy as np

from .io_utils import Part


@dataclass
class PartGeometry:
    part: Part
    raw_pixels: int                 # pixels with this value in the original mask
    area: int = 0                   # visible pixels after cleaning (working scale)
    mask: np.ndarray | None = None  # bool, working scale
    bbox: tuple = (0, 0, 0, 0)      # x0, y0, x1, y1 (working scale)
    centroid: tuple = (0.0, 0.0)
    diameter: float = 0.0           # equivalent circular diameter (working scale)
    rot_similarity: float = 0.0     # IoU of the mask with itself turned by 30 degrees
    points: np.ndarray | None = None   # (N,2) float outline points x,y used for matching
    normals: np.ndarray | None = None  # (N,) normal orientation in [0, pi)
    inward: np.ndarray | None = None   # (N,2) unit normal pointing into the part
    parents: List[int] = field(default_factory=list)
    children: List[int] = field(default_factory=list)
    visible: bool = False


def _odd(k: float) -> int:
    k = max(3, int(round(k)))
    return k if k % 2 else k + 1


def clean_part_mask(binary: np.ndarray, open_k: int, min_comp: int) -> np.ndarray:
    """Remove the anti-aliasing speckle and seam pixels a renderer leaves behind."""
    b = binary.astype(np.uint8)
    if open_k > 1:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
        b = cv2.morphologyEx(b, cv2.MORPH_OPEN, ker)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_comp
    return keep[lab]


def _crop_to_work(crop: np.ndarray, x0: int, y0: int, s: float, work_shape) -> Tuple[np.ndarray, int, int]:
    """Downscale a full-res crop into working coordinates without a full-frame resize.

    Pixel centres map as x_work = (x_full + 0.5) * s - 0.5, the same
    convention as cv2.resize. A box blur before sampling approximates the
    area averaging of INTER_AREA.
    """
    wh, ww = work_shape
    h, w = crop.shape
    wx0, wy0 = max(int(np.floor(x0 * s)) - 1, 0), max(int(np.floor(y0 * s)) - 1, 0)
    wx1, wy1 = min(int(np.ceil((x0 + w) * s)) + 1, ww), min(int(np.ceil((y0 + h) * s)) + 1, wh)
    f = crop.astype(np.float32)
    if s < 1.0:
        k = max(1, int(round(1.0 / s)))
        f = cv2.blur(f, (k, k), borderType=cv2.BORDER_CONSTANT)
    M = np.float32([[s, 0, s * (x0 + 0.5) - 0.5 - wx0], [0, s, s * (y0 + 0.5) - 0.5 - wy0]])
    out = cv2.warpAffine(f, M, (wx1 - wx0, wy1 - wy0), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out >= 0.5, wx0, wy0


def clean_masks(labels_full: np.ndarray, parts: List[Part], s: float,
                work_shape: tuple) -> Tuple[Dict[int, np.ndarray], Dict[int, int]]:
    """Per part: cleaned bool mask at working scale (or None) and raw pixel count."""
    H, W = labels_full.shape
    maxdim = max(H, W)
    open_k = _odd(0.002 * maxdim)                 # ~9 px on a 4k image
    min_comp_full = int((0.006 * maxdim) ** 2)    # ~580 px on a 4k image
    counts = np.bincount(labels_full.ravel(), minlength=max(256, max(p.value for p in parts) + 1))

    masks: Dict[int, np.ndarray] = {}
    raw: Dict[int, int] = {}
    for p in parts:
        raw[p.value] = int(counts[p.value])
        masks[p.value] = None
        if raw[p.value] == 0:
            continue
        eq = labels_full == p.value
        rows = np.flatnonzero(eq.any(axis=1))
        cols = np.flatnonzero(eq.any(axis=0))
        pad = open_k * 2
        x0, x1 = max(cols[0] - pad, 0), min(cols[-1] + pad + 1, W)
        y0, y1 = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, H)
        clean = clean_part_mask(eq[y0:y1, x0:x1], open_k, min_comp_full)
        if clean.sum() < min_comp_full:
            continue
        small, wx0, wy0 = _crop_to_work(clean, x0, y0, s, work_shape)
        if small.sum() < 30:
            continue
        m = np.zeros(work_shape, bool)
        m[wy0:wy0 + small.shape[0], wx0:wx0 + small.shape[1]] = small
        masks[p.value] = m
    return masks, raw


def warp_masks(masks: Dict[int, np.ndarray], M: np.ndarray, work_shape) -> Dict[int, np.ndarray]:
    """Apply the CAD-to-photo alignment (working scale) to every part mask."""
    wh, ww = work_shape
    out = {}
    for v, m in masks.items():
        if m is None:
            out[v] = None
            continue
        w = cv2.warpAffine(m.astype(np.uint8), M, (ww, wh), flags=cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        out[v] = w if w.sum() >= 30 else None
    return out


def geometry_from_masks(parts: List[Part], masks: Dict[int, np.ndarray], raw: Dict[int, int],
                        work_shape) -> Tuple[Dict[int, PartGeometry], np.ndarray]:
    """Outlines, normals, occlusion order and symmetry for every visible part."""
    geoms: Dict[int, PartGeometry] = {}
    label_work = np.zeros(work_shape, np.int32)
    # paint big parts first so a small part sitting on top keeps its pixels
    for p in sorted(parts, key=lambda q: -(0 if masks.get(q.value) is None else int(masks[q.value].sum()))):
        g = PartGeometry(part=p, raw_pixels=raw.get(p.value, 0))
        geoms[p.value] = g
        m = masks.get(p.value)
        if m is None:
            continue
        g.mask, g.area, g.visible = m, int(m.sum()), True
        label_work[m] = p.value
        ys, xs = np.nonzero(m)
        g.bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        g.centroid = (float(xs.mean()), float(ys.mean()))
        g.diameter = float(2.0 * np.sqrt(g.area / np.pi))
        g.rot_similarity = _rotational_similarity(m, g.bbox, g.centroid, 30.0)
    geoms = {p.value: geoms[p.value] for p in parts}   # keep JSON order

    _occlusion_relations(geoms, label_work)
    for g in geoms.values():
        if g.visible:
            _contour_points(g, label_work)
    return geoms, label_work


def _rotational_similarity(mask, bbox, centroid, angle_deg) -> float:
    """IoU of a part's mask with itself rotated about its centroid.

    Round parts (washers) give ~1, hexagons ~0.9, elongated or side-on
    parts much less. Used to decide whether a part may be matched at any
    in-plane rotation (a nut can be turned on its bolt; a bracket cannot).
    """
    x0, y0, x1, y1 = bbox
    pad = int(0.5 * max(x1 - x0, y1 - y0)) + 2
    H, W = mask.shape
    cx0, cy0 = max(x0 - pad, 0), max(y0 - pad, 0)
    crop = mask[cy0:min(y1 + pad + 1, H), cx0:min(x1 + pad + 1, W)].astype(np.uint8)
    R = cv2.getRotationMatrix2D((centroid[0] - cx0, centroid[1] - cy0), angle_deg, 1.0)
    rot = cv2.warpAffine(crop, R, (crop.shape[1], crop.shape[0]), flags=cv2.INTER_NEAREST) > 0
    a = crop > 0
    union = np.logical_or(a, rot).sum()
    return float(np.logical_and(a, rot).sum() / union) if union else 0.0


def _filled_area(mask: np.ndarray) -> float:
    """Area of the convex hull of the mask: the part's footprint with holes and occluded gaps filled."""
    pts = cv2.findNonZero(mask.astype(np.uint8))
    return float(cv2.contourArea(cv2.convexHull(pts))) if pts is not None else 0.0


def _occlusion_relations(geoms: Dict[int, PartGeometry], label_work: np.ndarray) -> None:
    """Q is a child of P when Q sits on top of P: most of Q's outer ring lies on P.

    The boundary between a child and its parent is produced by the child (it
    occludes the parent), so it is used as evidence for the child only.
    """
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    # Compare footprints (convex hulls): a washer mostly hidden by its nut
    # shows less visible area than the nut, but its footprint is larger.
    footprint = {v: _filled_area(g.mask) for v, g in geoms.items() if g.visible}
    for q, gq in geoms.items():
        if not gq.visible:
            continue
        m = gq.mask.astype(np.uint8)
        ring = (cv2.dilate(m, ker) > 0) & ~gq.mask
        vals = label_work[ring]
        if vals.size == 0:
            continue
        bc = np.bincount(vals)
        p = int(np.argmax(bc))
        if p != 0 and p != q and bc[p] >= 0.5 * vals.size and geoms.get(p) is not None \
                and geoms[p].visible and footprint[p] > footprint[q]:
            gq.parents.append(p)
            geoms[p].children.append(q)


def _contour_points(g: PartGeometry, label_work: np.ndarray) -> None:
    m = g.mask.astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if not cs:
        g.visible = False
        return
    pts = np.concatenate([c.reshape(-1, 2) for c in cs], 0).astype(np.float32)
    # normal from the gradient of the blurred mask (points inward)
    blur = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    xi, yi = pts[:, 0].astype(int), pts[:, 1].astype(int)
    nx, ny = gx[yi, xi], gy[yi, xi]
    mag = np.hypot(nx, ny)
    ok = mag > 1e-4                      # drop points with no defined normal (1-px slivers)
    pts, xi, yi, nx, ny, mag = pts[ok], xi[ok], yi[ok], nx[ok], ny[ok], mag[ok]
    if len(pts) == 0:
        g.visible = False
        return
    nx, ny = nx / mag, ny / mag

    H, W = m.shape
    # who is on the other side of the boundary?
    ox = np.clip(np.round(pts[:, 0] - 3.0 * nx).astype(int), 0, W - 1)
    oy = np.clip(np.round(pts[:, 1] - 3.0 * ny).astype(int), 0, H - 1)
    other = label_work[oy, ox]
    on_border = (xi <= 1) | (yi <= 1) | (xi >= W - 2) | (yi >= H - 2)
    owned = ~np.isin(other, g.children) & ~on_border & (other != g.part.value)
    if owned.sum() >= 12:
        pts, nx, ny = pts[owned], nx[owned], ny[owned]

    # subsample long outlines to keep matching cheap
    step = max(1, len(pts) // 1500)
    pts, nx, ny = pts[::step], nx[::step], ny[::step]
    g.points = pts
    g.inward = np.stack([nx, ny], 1).astype(np.float32)
    g.normals = np.mod(np.arctan2(ny, nx), np.pi).astype(np.float32)
