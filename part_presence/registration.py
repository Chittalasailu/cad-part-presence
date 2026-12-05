"""Global CAD-to-photo alignment.

The CAD view is rendered from roughly the same camera pose as the photo, so
only a small correction is needed. Intensity-based methods (ECC, feature
matching) struggle here: the render and the photo share almost no texture
and the photo background is busy. Instead we fit a similarity transform
(shift, scale, small rotation) that makes the CAD part outlines land on
photo edges of the same orientation, i.e. oriented chamfer matching, done
coarse-to-fine. The fit is kept only if it beats the identity.
"""
from __future__ import annotations

from typing import Dict

import cv2
import numpy as np

from .edges import oriented_edge_stack


def _similarity(tx, ty, s, a, cx, cy):
    ca, sa = np.cos(a) * s, np.sin(a) * s
    # rotate/scale about (cx, cy) then translate
    return np.array([[ca, -sa, cx - ca * cx + sa * cy + tx],
                     [sa, ca, cy - sa * cx - ca * cy + ty]], np.float32)


def _score(stack, tau, pts, bins, M):
    nb, H, W = stack.shape
    x = pts[:, 0] * M[0, 0] + pts[:, 1] * M[0, 1] + M[0, 2]
    y = pts[:, 0] * M[1, 0] + pts[:, 1] * M[1, 1] + M[1, 2]
    a = np.arctan2(M[1, 0], M[0, 0])
    b = (bins + int(round(a / (np.pi / nb)))) % nb
    xi = np.clip(np.round(x).astype(int), 0, W - 1)
    yi = np.clip(np.round(y).astype(int), 0, H - 1)
    return float(np.minimum(stack[b, yi, xi] / tau, 1.0).mean())


def estimate_similarity(geoms: Dict, mag: np.ndarray, theta: np.ndarray, tau: float,
                        n_bins: int = 8, max_shift_frac: float = 0.03, fine_stack: np.ndarray | None = None):
    """Return (2x3 matrix CAD -> photo at working scale, info).

    fine_stack: the tol=2 oriented edge stack, if the caller already has it.
    """
    pts, nrm = [], []
    for g in geoms.values():
        if g.visible and g.points is not None:
            pts.append(g.points)
            nrm.append(g.normals)
    if not pts:
        return np.eye(2, 3, dtype=np.float32), {"method": "identity (no outlines)"}
    pts = np.concatenate(pts)
    nrm = np.concatenate(nrm)
    if len(pts) > 4000:
        idx = np.linspace(0, len(pts) - 1, 4000).astype(int)
        pts, nrm = pts[idx], nrm[idx]
    bins = np.round(nrm / (np.pi / n_bins)).astype(int) % n_bins
    H, W = mag.shape
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()

    coarse = oriented_edge_stack(mag, theta, n_bins, tol_px=6)
    fine = fine_stack if fine_stack is not None else oriented_edge_stack(mag, theta, n_bins, tol_px=2)
    # the wide coarse search only needs a sparse set of outline points
    coarse_idx = np.linspace(0, len(pts) - 1, min(len(pts), 1500)).astype(int)
    ident = np.eye(2, 3, dtype=np.float32)
    base = _score(fine, tau, pts, bins, ident)

    R = int(max_shift_frac * max(H, W))

    def grid_search(stack, scales, angles, txs, tys, idx=None, plateau=False):
        P = pts if idx is None else pts[idx]
        B = bins if idx is None else bins[idx]
        TX, TY = [v.ravel() for v in np.meshgrid(txs, tys)]
        nb = stack.shape[0]
        best = (-1.0, 0, 0, 1.0, 0.0)
        for s in scales:
            for a in angles:
                M = _similarity(0, 0, s, a, cx, cy)
                x = P[:, 0] * M[0, 0] + P[:, 1] * M[0, 1] + M[0, 2]
                y = P[:, 0] * M[1, 0] + P[:, 1] * M[1, 1] + M[1, 2]
                b = (B + int(round(a / (np.pi / nb)))) % nb
                for c0 in range(0, len(TX), 256):
                    tx, ty = TX[c0:c0 + 256], TY[c0:c0 + 256]
                    xi = np.clip(np.round(x[None] + tx[:, None]).astype(int), 0, W - 1)
                    yi = np.clip(np.round(y[None] + ty[:, None]).astype(int), 0, H - 1)
                    sc = np.minimum(stack[b[None], yi, xi] / tau, 1.0).mean(1)
                    i = int(np.argmax(sc))
                    if sc[i] > best[0]:
                        bx, by = int(tx[i]), int(ty[i])
                        if plateau:
                            # the dilated edge map gives a flat top a few px wide: take its centre
                            near = sc >= sc[i] - 0.002
                            bx, by = int(round(tx[near].mean())), int(round(ty[near].mean()))
                        best = (float(sc[i]), bx, by, float(s), float(a))
        return best

    _, tx0, ty0, s0, a0 = grid_search(coarse, (0.97, 0.985, 1.0, 1.015, 1.03),
                                      np.deg2rad([-1.5, 0.0, 1.5]),
                                      np.arange(-R, R + 1, 4), np.arange(-R, R + 1, 4), coarse_idx)
    best = grid_search(fine, s0 + np.arange(-0.01, 0.0101, 0.005),
                       a0 + np.deg2rad(np.arange(-0.75, 0.76, 0.25)),
                       np.arange(tx0 - 7, tx0 + 8), np.arange(ty0 - 7, ty0 + 8), plateau=True)
    sc, tx, ty, s, a = best
    info = {"identity_score": round(base, 4), "aligned_score": round(sc, 4),
            "shift_px_work": [int(tx), int(ty)], "scale": round(float(s), 4),
            "rotation_deg": round(float(np.rad2deg(a)), 2)}
    if sc <= base + 0.005:
        info["method"] = "identity (no improvement from alignment)"
        return ident, info
    info["method"] = "oriented-chamfer similarity"
    return _similarity(tx, ty, s, a, cx, cy), info


def warp_image(img: np.ndarray, M: np.ndarray, shape) -> np.ndarray:
    H, W = shape[:2]
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def to_full_res(M_work: np.ndarray, s: float) -> np.ndarray:
    """Convert a working-scale matrix to full resolution (x_full = x_work / s)."""
    M = M_work.copy().astype(np.float64)
    M[:, 2] /= s
    return M.astype(np.float32)
