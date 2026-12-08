"""Drawing the results: annotated photo, annotated CAD view, absent-only view, panel.

Design choices
  * Present = green outline + light fill. Absent = red DASHED outline + HATCHED
    fill, so the two differ by pattern as well as colour (readable for
    colour-blind viewers and in greyscale prints).
  * Present but in the wrong place or of the wrong size (Problem 2 prototype)
    = amber: solid outline where it was found, dashed outline where the CAD
    puts it, and an arrow between them.
  * Colours meet WCAG AA (>= 4.5:1) for white text on the tag backgrounds.
  * Both views are cropped to the assembly, so the parts are large.
  * Tags avoid each other; a thin leader line connects a moved tag to its part.
  * "?" after a tag means low confidence.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .detector import ABSENT, NOT_VISIBLE, PRESENT, DetectionContext, ImageResult
from .placement import CANNOT_JUDGE, MISPLACED, OK, WRONG_SIZE

# BGR for OpenCV, RGB for Pillow
GREEN_BGR, RED_BGR, GREY_BGR = (55, 127, 26), (40, 40, 198), (122, 107, 95)
GREEN, RED, GREY = (26, 127, 55), (198, 40, 40), (95, 107, 122)
DARK, WHITE, INK = (31, 41, 51), (255, 255, 255), (31, 41, 51)
AMBER_BGR, AMBER = (0, 92, 179), (179, 92, 0)
STATUS_RGB = {PRESENT: GREEN, ABSENT: RED, NOT_VISIBLE: GREY}
FLAGS = (MISPLACED, WRONG_SIZE)


def _rgb(p) -> tuple:
    if p.status == PRESENT and p.placement in FLAGS:
        return AMBER
    return STATUS_RGB[p.status]


def placement_text(p) -> str:
    if p.placement == MISPLACED:
        return f"moved {np.hypot(*p.offset_px):.0f} px"
    if p.placement == WRONG_SIZE:
        return f"size {100 * p.size_ratio:.0f} %"
    if p.placement == OK:
        return "ok"
    if p.placement == CANNOT_JUDGE:
        return "cannot judge"
    return "-"

_FONT_CANDIDATES = {
    False: ["DejaVuSans.ttf", "segoeui.ttf", "arial.ttf", "Arial.ttf", "LiberationSans-Regular.ttf"],
    True: ["DejaVuSans-Bold.ttf", "segoeuib.ttf", "arialbd.ttf", "Arial Bold.ttf", "LiberationSans-Bold.ttf"],
}


@lru_cache(maxsize=32)
def font(size: int, bold: bool = False):
    dirs = []
    try:
        import matplotlib
        dirs.append(os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf"))
    except ImportError:
        pass
    dirs += [os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts"),
             "/usr/share/fonts/truetype/dejavu", "/Library/Fonts", ""]
    for name in _FONT_CANDIDATES[bold]:
        for d in dirs:
            try:
                return ImageFont.truetype(os.path.join(d, name) if d else name, size)
            except OSError:
                continue
    return ImageFont.load_default(size)


def short_name(name: str, n: int = 30) -> str:
    """Shorten from the middle: the end of a CAD name ('...BRep_1.017') is
    usually what tells two copies apart."""
    if len(name) <= n:
        return name
    head = (n - 1) // 2
    tail = n - 1 - head
    return name[:head] + "…" + name[-tail:]


def _text_size(draw, text, f) -> Tuple[int, int]:
    x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=f)
    return x1 - x0, y1 - y0


# --------------------------------------------------------------------- geometry
def crop_box(ctx: DetectionContext, margin: float = 0.07) -> Tuple[int, int, int, int]:
    """Union of all visible parts plus a margin, in working coordinates."""
    W, H = ctx.work_size
    boxes = [g.bbox for g in ctx.geoms.values() if g.visible]
    if not boxes:
        return 0, 0, W, H
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    m = int(margin * max(x1 - x0, y1 - y0))
    return max(x0 - m, 0), max(y0 - m, 0), min(x1 + m + 1, W), min(y1 + m + 1, H)


def _part_mask(ctx: DetectionContext, p, use_shift: bool) -> np.ndarray | None:
    g = ctx.geoms.get(p.value)
    if g is None or not g.visible:
        return None
    if not use_shift:
        return g.mask
    s = ctx.scale
    if p.placement in FLAGS and p.found_offset_px is not None:
        dx, dy, sc = p.found_offset_px[0] * s, p.found_offset_px[1] * s, p.found_scale or 1.0
    elif p.shift_px:
        dx, dy, sc = p.shift_px[0] * s, p.shift_px[1] * s, 1.0
    else:
        return g.mask
    if dx == 0 and dy == 0 and sc == 1.0:
        return g.mask
    cx, cy = g.centroid
    H, W = g.mask.shape
    M = np.float32([[sc, 0, (1 - sc) * cx + dx], [0, sc, (1 - sc) * cy + dy]])
    return cv2.warpAffine(g.mask.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0


def _hatch(shape, spacing: int = 9, width: int = 3) -> np.ndarray:
    yy, xx = np.indices(shape)
    return ((xx + yy) % spacing) < width


def _dashed(img, contours, color, thickness, dash=9, gap=6):
    for c in contours:
        pts = c.reshape(-1, 2)
        if len(pts) < 2:
            continue
        pts = np.vstack([pts, pts[:1]])
        seg = np.hypot(*np.diff(pts, axis=0).T)
        dist = np.concatenate([[0], np.cumsum(seg)])
        on = (dist % (dash + gap)) < dash
        for i in range(len(pts) - 1):
            if on[i]:
                cv2.line(img, tuple(int(v) for v in pts[i]), tuple(int(v) for v in pts[i + 1]),
                         color, thickness, cv2.LINE_AA)


# ---------------------------------------------------------------------- drawing
def annotate(base: np.ndarray, ctx: DetectionContext, result: ImageResult, show=(PRESENT, ABSENT),
             use_shift: bool = True, dim: bool = False, box=None) -> np.ndarray:
    """Overlay part regions on an image at working scale, crop, then add tags."""
    img = base.copy()
    if dim:
        img = (img * 0.55 + 25).astype(np.uint8)
    H, W = img.shape[:2]
    big_area = 0.08 * H * W
    parts = sorted([p for p in result.parts if p.status in show], key=lambda p: -(p.visible_px_full or 0))
    drawn = []
    out = img.copy()
    for p in parts:
        m = _part_mask(ctx, p, use_shift)
        if m is None:
            continue
        big = m.sum() > big_area
        if p.status == PRESENT and p.placement in FLAGS:
            out[m] = (img[m] * 0.6 + np.array(AMBER_BGR) * 0.4).astype(np.uint8)
        elif p.status == PRESENT and not big:
            out[m] = (img[m] * 0.68 + np.array(GREEN_BGR) * 0.32).astype(np.uint8)
        elif p.status == ABSENT:
            out[m] = (img[m] * 0.55 + np.array(RED_BGR) * 0.45).astype(np.uint8)
            out[m & _hatch(m.shape)] = RED_BGR
        drawn.append((p, m, big))
    for p, m, big in drawn:
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if p.status == ABSENT:
            cv2.drawContours(out, cs, -1, WHITE[::-1], 5, cv2.LINE_AA)   # halo for contrast
            _dashed(out, cs, RED_BGR, 3)
        elif p.placement in FLAGS:
            cv2.drawContours(out, cs, -1, WHITE[::-1], 5, cv2.LINE_AA)
            cv2.drawContours(out, cs, -1, AMBER_BGR, 3, cv2.LINE_AA)
            g = ctx.geoms[p.value]
            if use_shift:   # where the CAD puts it, and an arrow to where it is
                ce, _ = cv2.findContours(g.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                _dashed(out, ce, AMBER_BGR, 2, dash=7, gap=5)
                ys, xs = np.nonzero(m)
                a = (int(g.centroid[0]), int(g.centroid[1]))
                b = (int(xs.mean()), int(ys.mean()))
                if np.hypot(b[0] - a[0], b[1] - a[1]) > 6:
                    cv2.arrowedLine(out, a, b, WHITE[::-1], 5, cv2.LINE_AA, tipLength=0.25)
                    cv2.arrowedLine(out, a, b, AMBER_BGR, 2, cv2.LINE_AA, tipLength=0.25)
        else:
            cv2.drawContours(out, cs, -1, GREEN_BGR, 2, cv2.LINE_AA)

    x0, y0, x1, y1 = box or (0, 0, W, H)
    out = out[y0:y1, x0:x1].copy()
    labels = []
    for p, m, big in drawn:
        mm = m[y0:y1, x0:x1]
        ys, xs = np.nonzero(mm)
        if len(xs) == 0:
            continue
        if big:
            # inside the part, near its top-left corner
            row = ys.min() + max(8, int(0.03 * (ys.max() - ys.min())))
            cols = xs[ys == row] if np.any(ys == row) else xs
            anchor = (int(cols.min()) + 10, int(row) + 4, int(cols.min()) + 10, int(row) + 4)
            inside = True
        else:
            anchor = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
            inside = False
        text = f"#{p.value}"
        if p.status == ABSENT:
            text += f" {short_name(p.name)} MISSING"
        elif p.placement in FLAGS:
            text += f" {short_name(p.name, 22)} {placement_text(p).upper()}"
        if p.confidence == "low":
            text += " ?"
        labels.append((p, text, anchor, inside))
    return _draw_tags(out, labels)


def _draw_tags(img_bgr: np.ndarray, labels) -> np.ndarray:
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    W, H = pil.size
    fs = max(13, int(0.016 * max(W, H)))
    placed: List[Tuple[int, int, int, int]] = []
    # absent parts first so they get the best spots
    def urgent(p):
        return p.status == ABSENT or p.placement in FLAGS

    labels = sorted(labels, key=lambda l: (not urgent(l[0]), -(l[2][2] - l[2][0])))
    occupied = [l[2] for l in labels if urgent(l[0]) and not l[3]]

    def overlaps(r, others, pad=3):
        return any(not (r[2] + pad < o[0] or r[0] - pad > o[2] or r[3] + pad < o[1] or r[1] - pad > o[3])
                   for o in others)

    for p, text, (ax0, ay0, ax1, ay1), inside in labels:
        f = font(fs + (1 if urgent(p) else 0), bold=urgent(p))
        tw, th = _text_size(d, text, f)
        bw, bh = tw + 12, th + 10
        if inside:
            # slide along the top edge, then down the left edge, until clear of other parts' tags
            cands = [(ax0 + 28 * k, ay0) for k in range(12)] + [(ax0, ay0 + 28 * k) for k in range(1, 10)]
        else:
            g = 6
            cands = [(ax1 + g, ay0 - bh // 2), (ax1 + g, ay1 - bh // 2), (ax0 - bw - g, ay0 - bh // 2),
                     (ax0 - bw - g, ay1 - bh // 2), (ax0, ay0 - bh - g), (ax0, ay1 + g)]
            for k in range(1, 8):                      # walk further out if crowded
                cands += [(ax1 + g + 14 * k, ay0 - bh // 2 - (bh + 4) * k),
                          (ax1 + g + 14 * k, ay1 + (bh + 4) * (k - 1)),
                          (ax0 - bw - g - 14 * k, ay0 - bh // 2 - (bh + 4) * k)]
        chosen = None
        others = [o for o in occupied if o != (ax0, ay0, ax1, ay1)]
        for cx, cy in cands:
            cx, cy = int(min(max(cx, 2), W - bw - 2)), int(min(max(cy, 2), H - bh - 2))
            r = (cx, cy, cx + bw, cy + bh)
            if not overlaps(r, placed) and not overlaps(r, others, 0):
                chosen = r
                break
        if chosen is None:
            cx, cy = int(min(max(ax1 + 6, 2), W - bw - 2)), int(min(max(ay0, 2), H - bh - 2))
            chosen = (cx, cy, cx + bw, cy + bh)
        placed.append(chosen)
        col = _rgb(p)
        if not inside:
            # leader line from the tag to the nearest point of the part's box
            tx = min(max((chosen[0] + chosen[2]) // 2, ax0), ax1)
            ty = min(max((chosen[1] + chosen[3]) // 2, ay0), ay1)
            sx = chosen[0] if tx < chosen[0] else (chosen[2] if tx > chosen[2] else tx)
            sy = chosen[1] if ty < chosen[1] else (chosen[3] if ty > chosen[3] else ty)
            if abs(sx - tx) + abs(sy - ty) > 6:
                d.line([(sx, sy), (tx, ty)], fill=col, width=2)
        d.rounded_rectangle(chosen, radius=4, fill=col, outline=WHITE, width=1)
        d.text((chosen[0] + 6, chosen[1] + 5 - d.textbbox((0, 0), text, font=f)[1]), text, font=f, fill=WHITE)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def header(img: np.ndarray, title: str, result: ImageResult | None, legend: bool = False) -> np.ndarray:
    W = img.shape[1]
    h = (124 if legend else 92) if result is not None else 50
    bar = Image.new("RGB", (W, h), DARK)
    d = ImageDraw.Draw(bar)
    d.text((14, 10), title, font=font(22, True), fill=WHITE)
    if result is not None:
        s = result.summary()
        chips = [("Present", s[PRESENT], GREEN), ("Absent", s[ABSENT], RED),
                 ("Not visible in CAD view", s[NOT_VISIBLE], GREY)]
        pl = (result.registration or {}).get("placement")
        if pl:
            ps = result.placement_summary()
            if pl.get("location_judgeable"):
                chips.append(("Wrong place/size", ps[MISPLACED] + ps[WRONG_SIZE], AMBER))
                if ps[CANNOT_JUDGE]:
                    chips.append(("Place/size not judgeable", ps[CANNOT_JUDGE], GREY))
            else:
                chips.append(("Place/size: cannot judge here", None, GREY))
        x = 14
        f = font(17, True)
        for label, n, col in chips:
            txt = label if n is None else f"{label}: {n}"
            tw, th = _text_size(d, txt, f)
            if x + tw + 16 > W - 8:
                break
            d.rounded_rectangle((x, 46, x + tw + 16, 76), radius=5, fill=col)
            d.text((x + 8, 52), txt, font=f, fill=WHITE)
            x += tw + 26
        if legend:
            f = font(15)
            for txt in ("green = present   red dashed + hatched = missing   amber = wrong place or size   "
                        "? = low confidence", "red hatched = missing   amber = wrong place/size   ? = low conf."):
                if 14 + _text_size(d, txt, f)[0] <= W - 8:
                    d.text((14, 92), txt, font=f, fill=(203, 210, 217))
                    break
    return np.vstack([cv2.cvtColor(np.array(bar), cv2.COLOR_RGB2BGR), img])


def table_image(result: ImageResult, width: int) -> np.ndarray:
    """Judged parts (absent first), then one line listing the parts hidden in the CAD view."""
    def rank(p):
        return 0 if p.status == ABSENT else (1 if p.placement in FLAGS else 2)

    judged = sorted([p for p in result.parts if p.status != NOT_VISIBLE], key=lambda p: (rank(p), p.value))
    hidden = [p for p in result.parts if p.status == NOT_VISIBLE]
    fs, rh = 18, 30
    cols = [("#", 0.0), ("Part name (from JSON)", 0.04), ("Status", 0.37), ("Confidence", 0.47),
            ("Outline score", 0.58), ("Appearance z", 0.69), ("Place / size", 0.80)]
    tmp = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    hidden_text = "Not visible in this CAD view (hidden behind other parts, cannot be judged from one photo): " + \
                  ", ".join(f"#{p.value} {short_name(p.name, 22)}" for p in hidden)
    lines = _wrap(tmp, hidden_text, font(15), width - 40) if hidden else []
    h = 56 + rh * len(judged) + 16 + 22 * len(lines) + 16
    im = Image.new("RGB", (width, h), (250, 251, 252))
    d = ImageDraw.Draw(im)
    for name, fx in cols:
        d.text((20 + int(fx * width), 16), name, font=font(fs, True), fill=INK)
    d.line([(16, 46), (width - 16, 46)], fill=(203, 210, 217), width=2)
    for i, p in enumerate(judged):
        y = 56 + rh * i
        if p.status == ABSENT:
            d.rectangle((16, y - 4, width - 16, y + rh - 6), fill=(253, 236, 236))
        elif p.placement in FLAGS:
            d.rectangle((16, y - 4, width - 16, y + rh - 6), fill=(253, 242, 228))
        vals = [str(p.value), short_name(p.name, 40), p.status.lower(), p.confidence,
                "" if p.outline_score is None else f"{p.outline_score:.2f}",
                "-" if p.appearance_z is None else f"{p.appearance_z:.1f}", placement_text(p)]
        for (name, fx), v in zip(cols, vals):
            bold = name == "Status" or (name == "Place / size" and p.placement in FLAGS)
            colr = STATUS_RGB[p.status] if name == "Status" else (
                AMBER if name == "Place / size" and p.placement in FLAGS else
                GREY if name == "Place / size" else INK)
            d.text((20 + int(fx * width), y), v, font=font(fs, bold), fill=colr)
    y = 56 + rh * len(judged) + 12
    for ln in lines:
        d.text((20, y), ln, font=font(15), fill=GREY)
        y += 22
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def _warning_banner(result: ImageResult, width: int) -> List[np.ndarray]:
    """Input warnings (wrong CAD for the photo, stretched aspect ratio) in amber, so a screenshot shows them."""
    warns = (result.input_check or {}).get("warnings", [])
    if not warns:
        return []
    f = font(17, True)
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines = [ln for w in warns for ln in _wrap(d, "WARNING: " + w, f, width - 40)]
    im = Image.new("RGB", (width, 20 + 26 * len(lines)), AMBER)
    d = ImageDraw.Draw(im)
    for i, ln in enumerate(lines):
        d.text((20, 10 + 26 * i), ln, font=f, fill=WHITE)
    return [cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)]


def _wrap(d, text, f, max_w) -> List[str]:
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if _text_size(d, t, f)[0] <= max_w:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def make_outputs(ctx: DetectionContext, result: ImageResult, title: str):
    """Return dict of name -> BGR image."""
    size = ctx.work_size
    real_w = cv2.resize(ctx.real, size, interpolation=cv2.INTER_AREA)
    cad_w = cv2.resize(ctx.cad_aligned, size, interpolation=cv2.INTER_AREA)
    box = crop_box(ctx)

    real_ann = annotate(real_w, ctx, result, box=box)
    cad_ann = annotate(cad_w, ctx, result, use_shift=False, box=box)
    absent = annotate(real_w, ctx, result, show=(ABSENT,), dim=True, box=box)
    if result.summary()[ABSENT] == 0:
        pil = Image.fromarray(cv2.cvtColor(absent, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        d.rounded_rectangle((16, 16, 420, 70), radius=6, fill=GREEN)
        d.text((30, 28), "No missing parts detected", font=font(24, True), fill=WHITE)
        absent = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    real_h = header(real_ann, f"Real photo  {title}", result, legend=True)
    cad_h = header(cad_ann, "CAD view (aligned to the photo)", result, legend=True)
    absent_h = header(absent, f"Missing parts  {title}", result)

    pair = np.hstack([cad_h, np.full((cad_h.shape[0], 10, 3), 255, np.uint8), real_h])
    rows = [pair] + _warning_banner(result, pair.shape[1]) + [table_image(result, pair.shape[1])]
    panel = np.vstack(rows)
    return {"real_annotated": real_h, "cad_annotated": cad_h, "absent_only": absent_h, "panel": panel}
