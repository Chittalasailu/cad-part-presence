"""Drawing the results: annotated photo, annotated CAD view, absent-only view, panel."""
from __future__ import annotations

from typing import List

import cv2
import numpy as np

from .detector import ABSENT, NOT_VISIBLE, PRESENT, ImageResult

GREEN = (60, 190, 60)
RED = (40, 40, 230)
GREY = (150, 150, 150)
WHITE = (255, 255, 255)
DARK = (35, 35, 35)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _shifted_mask(mask: np.ndarray, shift) -> np.ndarray:
    if shift is None or (shift[0] == 0 and shift[1] == 0):
        return mask
    H, W = mask.shape
    M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    return cv2.warpAffine(mask.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0


def _tag(img, text, org, color, scale=0.5, thick=1):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    x, y = int(org[0]), int(org[1])
    x = min(max(x, 0), img.shape[1] - tw - 6)
    y = min(max(y, th + 6), img.shape[0] - 2)
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y + 2), color, -1)
    cv2.putText(img, text, (x + 3, y - 3), FONT, scale, WHITE, thick, cv2.LINE_AA)


def annotate(base: np.ndarray, det, result: ImageResult, show=(PRESENT, ABSENT),
             use_shift: bool = True, dim_background: bool = False, label_names: bool = False) -> np.ndarray:
    """Overlay part regions on an image at working scale.

    PRESENT parts get a green outline and light fill; ABSENT parts a red
    outline and stronger fill. Very large parts (housing, cover) get an
    outline only, so they do not tint the whole picture.
    """
    img = base.copy()
    if dim_background:
        img = (img * 0.55 + 25).astype(np.uint8)
    H, W = img.shape[:2]
    s = det._scale
    overlay = img.copy()
    order = sorted([p for p in result.parts if p.status in show],
                   key=lambda p: -(p.visible_px_full or 0))   # big first, small on top
    outlines = []
    for p in order:
        g = det._geoms.get(p.value)
        if g is None or not g.visible:
            continue
        sh = (p.shift_px[0] * s, p.shift_px[1] * s) if (use_shift and p.shift_px) else None
        m = _shifted_mask(g.mask, sh)
        color = GREEN if p.status == PRESENT else RED
        big = g.area > 0.08 * H * W
        if not big:
            overlay[m] = color
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outlines.append((cs, color, 3 if p.status == ABSENT else 2, p, m))
    alpha_present, alpha_absent = 0.30, 0.55
    # blend present and absent fills with different strengths
    out = img.copy()
    pres_mask = np.zeros((H, W), bool)
    abs_mask = np.zeros((H, W), bool)
    for cs, color, _, p, m in outlines:
        g = det._geoms[p.value]
        if g.area > 0.08 * H * W:
            continue
        if p.status == PRESENT:
            pres_mask |= m
        else:
            abs_mask |= m
    out[pres_mask] = (img[pres_mask] * (1 - alpha_present) + overlay[pres_mask] * alpha_present).astype(np.uint8)
    out[abs_mask] = (img[abs_mask] * (1 - alpha_absent) + overlay[abs_mask] * alpha_absent).astype(np.uint8)
    for cs, color, th, p, m in outlines:
        cv2.drawContours(out, cs, -1, color, th, cv2.LINE_AA)
    # labels: absent parts last so they stay readable
    for cs, color, th, p, m in sorted(outlines, key=lambda o: o[3].status == ABSENT):
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            continue
        g = det._geoms[p.value]
        if g.area > 0.08 * H * W:
            x, y = xs.min() + 8, ys.min() + 26
        else:
            x, y = xs.max() + 4, ys.min() + 14
        text = f"#{p.value}"
        if label_names or p.status == ABSENT:
            text += f" {short_name(p.name)}"
            if p.status == ABSENT:
                text += " - MISSING"
        _tag(out, text, (x, y), color, 0.5 if p.status == PRESENT else 0.55)
    return out


def short_name(name: str, n: int = 26) -> str:
    return name if len(name) <= n else name[:n - 3] + "..."


def header(img: np.ndarray, title: str, result: ImageResult, h: int = 64) -> np.ndarray:
    W = img.shape[1]
    bar = np.full((h, W, 3), DARK, np.uint8)
    cv2.putText(bar, title, (14, 26), FONT, 0.7, WHITE, 2, cv2.LINE_AA)
    s = result.summary()
    x = 14
    for label, n, col in (("PRESENT", s[PRESENT], GREEN), ("ABSENT", s[ABSENT], RED),
                          ("NOT VISIBLE IN CAD VIEW", s[NOT_VISIBLE], GREY)):
        txt = f"{label}: {n}"
        (tw, th), _ = cv2.getTextSize(txt, FONT, 0.55, 1)
        cv2.rectangle(bar, (x, 36), (x + tw + 12, 58), col, -1)
        cv2.putText(bar, txt, (x + 6, 53), FONT, 0.55, WHITE, 1, cv2.LINE_AA)
        x += tw + 24
    return np.vstack([bar, img])


def table_image(result: ImageResult, width: int) -> np.ndarray:
    """All parts from the JSON, two columns, coloured by status."""
    rows = result.parts
    half = (len(rows) + 1) // 2
    cols = [rows[:half], rows[half:]]
    rh = 24
    h = 40 + rh * half + 10
    img = np.full((h, width, 3), 250, np.uint8)
    cw = width // 2
    for ci, col in enumerate(cols):
        x0 = ci * cw + 12
        cv2.putText(img, "#   part name (from JSON)", (x0, 26), FONT, 0.5, DARK, 1, cv2.LINE_AA)
        cv2.putText(img, "status", (x0 + 470, 26), FONT, 0.5, DARK, 1, cv2.LINE_AA)
        for ri, p in enumerate(col):
            y = 40 + rh * ri + 17
            color = {PRESENT: GREEN, ABSENT: RED, NOT_VISIBLE: GREY}[p.status]
            cv2.putText(img, f"{p.value:<3d} {short_name(p.name, 40)}", (x0, y), FONT, 0.45, DARK, 1, cv2.LINE_AA)
            st = {NOT_VISIBLE: "not visible"}.get(p.status, p.status.lower())
            if p.status != NOT_VISIBLE and p.confidence == "low":
                st += " (low conf.)"
            cv2.putText(img, st, (x0 + 470, y), FONT, 0.45, color, 1 if p.status == NOT_VISIBLE else 2,
                        cv2.LINE_AA)
    return img


def make_outputs(det, result: ImageResult, title: str):
    """Return dict of name -> BGR image."""
    s = det._scale
    H, W = det._real.shape[:2]
    size = (int(round(W * s)), int(round(H * s)))
    real_w = cv2.resize(det._real, size, interpolation=cv2.INTER_AREA)
    cad_w = cv2.resize(det._cad_aligned, size, interpolation=cv2.INTER_AREA)

    real_ann = annotate(real_w, det, result)
    cad_ann = annotate(cad_w, det, result, use_shift=False)
    absent_only = annotate(real_w, det, result, show=(ABSENT,), dim_background=True)
    if result.summary()[ABSENT] == 0:
        cv2.putText(absent_only, "No missing parts detected", (20, 50), FONT, 1.2, GREEN, 3, cv2.LINE_AA)

    real_ann_h = header(real_ann, f"REAL: {title}", result)
    cad_ann_h = header(cad_ann, "CAD (aligned to photo)", result)
    absent_h = header(absent_only, f"MISSING PARTS: {title}", result)

    pair = np.hstack([cad_ann_h, np.full((cad_ann_h.shape[0], 8, 3), 255, np.uint8), real_ann_h])
    panel = np.vstack([pair, table_image(result, pair.shape[1])])
    return {"real_annotated": real_ann_h, "cad_annotated": cad_ann_h,
            "absent_only": absent_h, "panel": panel}
