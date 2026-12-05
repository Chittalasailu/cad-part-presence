"""Scoring a part's CAD outline against the photo at a given pose.

Used by the presence check (cue A, scale fixed at 1) and by the placement
check (wider shift search plus scale, Problem 2 prototype).
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

from .masks import PartGeometry


def pose_search(g: PartGeometry, stack: np.ndarray, tau: float, *, ridge_ratio: float, ridge_offset: float,
                rots: Iterable[float], scales: Iterable[float], DX: np.ndarray, DY: np.ndarray,
                center: tuple = (0.0, 0.0), max_points: Optional[int] = None,
                plateau: Optional[float] = None, ridge_min_px: float = 4.0) -> dict:
    """Best ridge score over rotations (rad) x scales x shifts (DX, DY, working px).

    The outline is rotated and scaled about the part's centroid, then moved
    by center + (dx, dy). An outline point counts when the photo has a strong
    edge of the right orientation there (>= tau) that also peaks on the
    outline: it is at least ridge_ratio x the edge strength a little to
    either side (ridge_offset x part diameter away, at least ridge_min_px;
    the detector raises that floor for blurred photos, where an edge is
    spread over several pixels).

    With plateau set, the returned shift is the centre of all shifts that
    score within `plateau` of the best one (the dilated edge map gives a flat
    top a few px wide; its first maximum would bias the measured position).
    """
    nb, wh, ww = stack.shape
    pts, inward, normals = g.points, g.inward, g.normals
    if max_points and len(pts) > max_points:
        idx = np.linspace(0, len(pts) - 1, max_points).astype(int)
        pts, inward, normals = pts[idx], inward[idx], normals[idx]
    cx, cy = g.centroid
    P = pts - np.array([cx, cy], np.float32)
    DX = np.asarray(DX, np.float32)
    DY = np.asarray(DY, np.float32)
    best = None
    for s in scales:
        off = max(ridge_min_px, ridge_offset * g.diameter * s)
        for a in rots:
            ca, sa = np.cos(a), np.sin(a)
            rx = s * (P[:, 0] * ca - P[:, 1] * sa) + cx + center[0]
            ry = s * (P[:, 0] * sa + P[:, 1] * ca) + cy + center[1]
            nx = inward[:, 0] * ca - inward[:, 1] * sa
            ny = inward[:, 0] * sa + inward[:, 1] * ca
            b = (np.round(np.mod(normals + a, np.pi) / (np.pi / nb)).astype(int) % nb)[None, :]

            def sample(ox, oy):
                xs = np.clip(np.round(rx[None, :] + ox[None, :] + DX[:, None]).astype(int), 0, ww - 1)
                ys = np.clip(np.round(ry[None, :] + oy[None, :] + DY[:, None]).astype(int), 0, wh - 1)
                return stack[b, ys, xs]

            z = np.zeros_like(rx)
            on = sample(z, z)
            beside = np.maximum(sample(nx * off, ny * off), sample(-nx * off, -ny * off))
            score = ((on >= tau) & (on >= ridge_ratio * beside)).mean(1)
            i = int(np.argmax(score))
            if best is None or score[i] > best["score"]:
                bx, by = float(DX[i]), float(DY[i])
                if plateau is not None:
                    near = score >= score[i] - plateau
                    bx, by = float(DX[near].mean()), float(DY[near].mean())
                best = {"score": float(score[i]), "shift": (float(center[0]) + bx, float(center[1]) + by),
                        "rot": float(a), "scale": float(s)}
    return best
