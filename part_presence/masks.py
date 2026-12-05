"""Mask cleaning and per-part geometry (contour points, normals, occlusion order)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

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
    points: np.ndarray | None = None   # (N,2) float contour points x,y used for matching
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


def build_geometry(labels_full: np.ndarray, parts: List[Part], scale: float,
                   work_shape: tuple) -> Dict[int, PartGeometry]:
    """Clean each part's mask at full resolution, then derive geometry at working scale."""
    H, W = labels_full.shape
    maxdim = max(H, W)
    open_k = _odd(0.002 * maxdim)            # ~9 px on a 4k image
    min_comp_full = int((0.006 * maxdim) ** 2)  # ~580 px on a 4k image

    counts = np.bincount(labels_full.ravel(), minlength=256)
    geoms: Dict[int, PartGeometry] = {}
    wh, ww = work_shape
    label_work = np.zeros(work_shape, np.int32)

    for p in parts:
        g = PartGeometry(part=p, raw_pixels=int(counts[p.value]) if p.value < len(counts) else 0)
        geoms[p.value] = g
        if g.raw_pixels == 0:
            continue
        ys, xs = np.nonzero(labels_full == p.value)
        pad = open_k * 2
        x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, W)
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, H)
        crop = labels_full[y0:y1, x0:x1] == p.value
        clean = clean_part_mask(crop, open_k, min_comp_full)
        if clean.sum() < min_comp_full:
            continue
        full = np.zeros((H, W), np.uint8)
        full[y0:y1, x0:x1] = clean
        small = cv2.resize(full * 255, (ww, wh), interpolation=cv2.INTER_AREA) >= 128
        if small.sum() < 30:
            continue
        g.mask = small
        g.area = int(small.sum())
        g.visible = True
        label_work[small] = p.value

    # geometry, contours and normals
    for v, g in geoms.items():
        if not g.visible:
            continue
        ys, xs = np.nonzero(g.mask)
        g.bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        g.centroid = (float(xs.mean()), float(ys.mean()))
        g.diameter = float(2.0 * np.sqrt(g.area / np.pi))

    _occlusion_relations(geoms, label_work)
    for v, g in geoms.items():
        if g.visible:
            _contour_points(g, geoms, label_work)
    return geoms, label_work


def _occlusion_relations(geoms: Dict[int, PartGeometry], label_work: np.ndarray) -> None:
    """Q is a child of P when Q sits on top of P: most of Q's outer ring lies on P.

    The boundary between a child and its parent is produced by the child (it
    occludes the parent), so it is used as evidence for the child only.
    """
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for q, gq in geoms.items():
        if not gq.visible:
            continue
        m = gq.mask.astype(np.uint8)
        ring = (cv2.dilate(m, ker) > 0) & ~gq.mask
        vals = label_work[ring]
        if vals.size == 0:
            continue
        bc = np.bincount(vals, minlength=256)
        p = int(np.argmax(bc))
        if p != 0 and p != q and bc[p] >= 0.5 * vals.size and geoms.get(p) is not None \
                and geoms[p].visible and geoms[p].area > gq.area:
            gq.parents.append(p)
            geoms[p].children.append(q)


def _contour_points(g: PartGeometry, geoms: Dict[int, PartGeometry], label_work: np.ndarray) -> None:
    m = g.mask.astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    pts = np.concatenate([c.reshape(-1, 2) for c in cs], 0).astype(np.float32) if cs else np.zeros((0, 2), np.float32)
    if len(pts) == 0:
        g.visible = False
        return
    # normal from the gradient of the blurred mask (points inward)
    blur = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    xi, yi = pts[:, 0].astype(int), pts[:, 1].astype(int)
    nx, ny = gx[yi, xi], gy[yi, xi]
    mag = np.hypot(nx, ny) + 1e-6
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

    # subsample long contours to keep matching cheap
    step = max(1, len(pts) // 1500)
    pts, nx, ny = pts[::step], nx[::step], ny[::step]
    g.points = pts
    g.inward = np.stack([nx, ny], 1).astype(np.float32)
    g.normals = np.mod(np.arctan2(ny, nx), np.pi).astype(np.float32)
