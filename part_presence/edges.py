"""Colour gradient and orientation-binned edge maps.

Edges are used instead of raw colour because the CAD render and the photo
look very different (material, lighting, background); the geometry of the
boundaries is what the two images share.
"""
from __future__ import annotations

import cv2
import numpy as np


def color_gradient(img_bgr: np.ndarray, sigma: float = 1.2):
    """Per-pixel gradient of the Lab channel with the strongest response.

    Returns magnitude M (float32) and orientation theta in [0, pi).
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (0, 0), sigma)
    best_m = None
    best_gx = best_gy = None
    for c in range(3):
        w = 1.0 if c == 0 else 1.5  # chroma edges count a little more
        gx = cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0, ksize=3) * w
        gy = cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1, ksize=3) * w
        m = gx * gx + gy * gy
        if best_m is None:
            best_m, best_gx, best_gy = m, gx, gy
        else:
            sel = m > best_m
            best_m = np.where(sel, m, best_m)
            best_gx = np.where(sel, gx, best_gx)
            best_gy = np.where(sel, gy, best_gy)
    mag = np.sqrt(best_m)
    theta = np.mod(np.arctan2(best_gy, best_gx), np.pi).astype(np.float32)
    return mag.astype(np.float32), theta


def _blur_from_ratio(r: float, pre_sigma: float, probe_sigma: float) -> float:
    s_total = probe_sigma / np.sqrt(max(r * r - 1.0, 1e-6))
    return float(np.sqrt(max(s_total ** 2 - pre_sigma ** 2, 0.0)))


def estimate_blur(img_bgr: np.ndarray, pre_sigma: float = 1.2, probe_sigma: float = 2.5,
                  directional: bool = False):
    """Gaussian blur of the photo beyond pre_sigma, in px (about 0 for a sharp photo).

    Re-blur ratio at strong edge peaks: a step edge blurred by s has peak gradient
    proportional to 1/s, so blurring it further by p lowers the peak by
    sqrt(s^2 + p^2) / s, which gives s.

    With directional=True, returns (overall, worst direction): the same estimate
    per edge orientation (4 bins), whose maximum catches one-directional blur
    (camera shake, motion) that the overall median dilutes with sharp edges of
    the other orientations.
    """
    L = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)

    def grad(sig):
        b = cv2.GaussianBlur(L, (0, 0), sig)
        gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1)
        return np.hypot(gx, gy), np.arctan2(gy, gx)

    (g1, th), (g2, _) = grad(pre_sigma), grad(float(np.hypot(pre_sigma, probe_sigma)))
    peak = (g1 >= cv2.dilate(g1, np.ones((5, 5), np.uint8))) & (g1 >= np.percentile(g1, 99.5)) & (g1 > 0)
    if peak.sum() < 50:
        return (0.0, 0.0) if directional else 0.0
    ratio = g1[peak] / np.maximum(g2[peak], 1e-6)
    overall = _blur_from_ratio(float(np.median(ratio)), pre_sigma, probe_sigma)
    if not directional:
        return overall
    # per orientation, the strongest edges *of that orientation*: blurred edges are weaker, so a
    # global strength cut would keep only the sharp orientations
    nms = (g1 >= cv2.dilate(g1, np.ones((5, 5), np.uint8))) & (g1 > 0)
    bins = (np.round(np.mod(th, np.pi) / (np.pi / 4)).astype(int)) % 4
    worst = overall
    for k in range(4):
        cand = nms & (bins == k)
        if cand.sum() < 200:
            continue
        sel = cand & (g1 >= np.percentile(g1[cand], 97.0))
        if sel.sum() >= 30:
            rk = float(np.median(g1[sel] / np.maximum(g2[sel], 1e-6)))
            worst = max(worst, _blur_from_ratio(rk, pre_sigma, probe_sigma))
    return overall, worst


def oriented_edge_stack(mag: np.ndarray, theta: np.ndarray, n_bins: int = 8,
                        tol_px: int = 2) -> np.ndarray:
    """E[k] = gradient energy whose orientation is close to bin k, spread by tol_px.

    Orientation weighting uses max(0, cos(2*d))**3, which halves the weight at
    about 20 degrees and is zero beyond 45 degrees. The max filter gives the
    small positional tolerance needed for imperfect CAD-to-photo alignment.
    """
    k = 2 * tol_px + 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    stack = np.empty((n_bins,) + mag.shape, np.float32)
    for b in range(n_bins):
        phi = b * np.pi / n_bins
        w = np.cos(2.0 * (theta - phi))
        np.maximum(w, 0, out=w)
        w = w * w * w
        stack[b] = cv2.dilate(mag * w, ker)
    return stack
