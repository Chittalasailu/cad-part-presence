"""Writing results: per-image JSON, a CSV of every decision, and an HTML report."""
from __future__ import annotations

import csv
import html
import json
import os
from typing import List, Tuple

from .detector import ABSENT, NOT_VISIBLE, PRESENT, ImageResult

_ORDER = {ABSENT: 0, PRESENT: 2, NOT_VISIBLE: 3}
_FLAGS = ("MISPLACED", "WRONG_SIZE")


def _score(p) -> str:
    if p.outline_score is None:
        return ""
    return f"{p.outline_score:.2f}" + ("" if p.score_se is None else f" &plusmn; {p.score_se:.2f}")


def _rank(p):
    return 1 if p.status == PRESENT and p.placement in _FLAGS else _ORDER[p.status]


def _place(p) -> str:
    if p.placement == "MISPLACED":
        return f"misplaced: {p.placement_reason}"
    if p.placement == "WRONG_SIZE":
        return f"wrong size: {p.placement_reason}"
    if p.placement == "OK":
        return "ok"
    if p.placement == "CANNOT_JUDGE":
        return "cannot judge"
    return ""


def _place_note(pl: dict) -> str:
    """Which part types the place / size check could judge in this photo, and why not the others."""
    tol = 100 * pl["position_tol"]
    rows = []
    for t, d in (pl.get("by_type") or {}).items():
        lu = d.get("location_uncertainty")
        if lu is None:
            rows.append(f"{html.escape(t)}: {d['parts']} measured cop{'y' if d['parts'] == 1 else 'ies'}, "
                        f"too few to estimate the uncertainty")
        else:
            rows.append(f"{html.escape(t)}: located to &plusmn;{100 * lu:.0f} % of part size"
                        + (" (judged)" if lu <= pl["position_tol"] else f" (above the {tol:.0f} % tolerance)"))
    head = ("Place / size check: judged for " + ", ".join(html.escape(t) for t in pl["judged_types"])
            if pl.get("location_judgeable") else "Place / size check: cannot judge in this photo")
    why = (" Parts of a type are judged only when three or more copies were measured and, predicted from the "
           "other parts, they land within the tolerance; otherwise the CAD view and the photo's viewpoint differ "
           "too much for that type.")
    return f"<div class='warn'>{head}.{why}<br>" + "<br>".join(rows) + "</div>"


def write_json(result: ImageResult, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2)


def write_csv(rows: List[Tuple[str, str, ImageResult]], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "real_image", "pixel_value", "part_name", "status", "confidence",
                    "outline_score", "outline_score_se", "appearance_z", "visible_px", "reason", "placement", "offset_dx_px",
                    "offset_dy_px", "offset_rel", "size_ratio", "placement_reason"])
        for case, img, r in rows:
            for p in r.parts:
                off = p.offset_px or (None, None)
                w.writerow([case, img, p.value, p.name, p.status, p.confidence, p.outline_score,
                            p.score_se, p.appearance_z, p.visible_px_full, p.reason, p.placement, off[0], off[1],
                            p.offset_rel, p.size_ratio, p.placement_reason])


# Colours chosen for >= 4.5:1 contrast with white text (WCAG AA).
_CSS = """
body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f4f5f7;color:#1f2933}
header{background:#1f2933;color:#fff;padding:22px 32px}
header h1{margin:0 0 6px;font-size:22px} header p{margin:0;color:#cbd2d9;font-size:14px}
main{padding:20px 32px;max-width:1700px}
section{background:#fff;border-radius:8px;padding:18px 22px;margin:0 0 26px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
h2{margin:0 0 4px;font-size:19px} .sub{color:#52606d;font-size:13px;margin-bottom:12px}
.chips span{display:inline-block;padding:4px 10px;border-radius:12px;color:#fff;font-size:13px;margin-right:6px}
.p{background:#1a7f37}.a{background:#c62828}.n{background:#5f6b7a}.w{background:#b35c00}
.warn{background:#fff4e5;border-left:4px solid #b35c00;padding:8px 12px;margin:10px 0;font-size:13px}
.imgs{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:14px 0}
.imgs img{width:100%;border-radius:4px;border:1px solid #e4e7eb}
.imgs figure{margin:0} figcaption{font-size:13px;color:#52606d;margin-top:4px}
details{margin:6px 0 14px} summary{cursor:pointer;color:#1f2933;font-size:14px}
details img{width:100%;margin-top:8px;border:1px solid #e4e7eb;border-radius:4px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{border-bottom:1px solid #e4e7eb;padding:5px 8px;text-align:left;vertical-align:top}
th{background:#f5f7fa} td.st{font-weight:600}
tr.ABSENT{background:#fdecec} tr.ABSENT td.st{color:#b71c1c} tr.PRESENT td.st{color:#1a7f37}
tr.FLAG{background:#fdf2e4} tr.FLAG td.pl{color:#b35c00;font-weight:600} td.pl{color:#52606d}
tr.NOT_VISIBLE td{color:#52606d}
.overview td,.overview th{text-align:center}
@media (max-width:1000px){.imgs{grid-template-columns:1fr}}
"""


def _src(path: str) -> str:
    return html.escape(path.replace(os.sep, "/"), quote=True)


def write_html(entries, path: str, title: str = "CAD vs real part presence check") -> None:
    """entries: list of dicts with case, image, result, files (name -> relative path)."""
    esc = html.escape
    out = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
           f"<meta name='viewport' content='width=device-width,initial-scale=1'><title>{esc(title)}</title>"
           f"<style>{_CSS}</style></head><body>"]
    out.append(f"<header><h1>{esc(title)}</h1><p>Green solid outline = part found in the photo &middot; "
               f"Red dashed, hatched = part from the CAD model missing in the photo &middot; Amber = present but in "
               f"the wrong place or of the wrong size (Problem 2 prototype) &middot; Grey = hidden in this CAD view, "
               f"cannot be judged from one photo &middot; ? = low confidence</p></header><main>")

    out.append("<section><h2>Overview</h2><table class='overview'><tr><th>Case</th><th>Real image</th>"
               "<th>Present</th><th>Absent</th><th>Not visible</th><th>Missing parts</th>"
               "<th>Place / size check</th></tr>")
    for e in entries:
        s = e["result"].summary()
        missing = ", ".join(f"#{p.value} {esc(p.name)}" for p in e["result"].parts if p.status == ABSENT) or "none"
        pl = (e["result"].registration or {}).get("placement") or {}
        ps = e["result"].placement_summary()
        if not pl:
            place = "off"
        elif pl.get("location_judgeable"):
            place = (f"{ps['MISPLACED']} misplaced, {ps['WRONG_SIZE']} wrong size, {ps['OK']} ok"
                     + (f", {ps['CANNOT_JUDGE']} cannot judge" if ps['CANNOT_JUDGE'] else ""))
        else:
            place = "cannot judge"
        out.append(f"<tr><td>{esc(e['case'])}</td><td>{esc(e['image'])}</td>"
                   f"<td>{s[PRESENT]}</td><td>{s[ABSENT]}</td><td>{s[NOT_VISIBLE]}</td>"
                   f"<td style='text-align:left'>{missing}</td><td>{place}</td></tr>")
    out.append("</table></section>")

    for e in entries:
        r: ImageResult = e["result"]
        s = r.summary()
        f = e["files"]
        label = f"{e['case']} / {e['image']}"
        out.append(f"<section><h2>{esc(label)}</h2>"
                   f"<div class='sub'>CAD: {esc(os.path.basename(r.cad_path))} &middot; mask: "
                   f"{esc(os.path.basename(r.mask_path))} &middot; alignment: "
                   f"{esc(str(r.registration.get('method', '')))}</div>"
                   f"<div class='chips'><span class='p'>Present {s[PRESENT]}</span>"
                   f"<span class='a'>Absent {s[ABSENT]}</span><span class='n'>Not visible {s[NOT_VISIBLE]}</span>"
                   + (f"<span class='w'>Wrong place/size {r.placement_summary()['MISPLACED'] + r.placement_summary()['WRONG_SIZE']}</span>"
                      if (r.registration or {}).get("placement", {}).get("location_judgeable") else "")
                   + "</div>")
        chk = r.input_check or {}
        notes = list(chk.get("warnings", []))
        if chk.get("mask_values_not_in_json"):
            notes.append(f"Mask values with no entry in the JSON (ignored): {chk['mask_values_not_in_json']}")
        if chk and chk.get("found_in_mask", 0) < chk.get("json_values", 0):
            notes.append(f"Only {chk['found_in_mask']} of {chk['json_values']} JSON parts occur in the mask.")
        for n in notes:
            out.append(f"<div class='warn'>{esc(n)}</div>")
        figs = [("cad_annotated", "1. Parts on the CAD image (green present, red missing in the photo)"),
                ("real_annotated", "1. Parts on the real image"),
                ("absent_only", "2. Parts absent in the real image")]
        out.append("<div class='imgs'>")
        for key, cap in figs:
            if key in f:
                out.append(f"<figure><a href='{_src(f[key])}'><img src='{_src(f[key])}' "
                           f"alt='{esc(cap + ' - ' + label, quote=True)}' loading='lazy'></a>"
                           f"<figcaption>{esc(cap)}</figcaption></figure>")
        out.append("</div>")
        if "panel" in f:
            out.append(f"<details><summary>Side-by-side panel with part table</summary>"
                       f"<img src='{_src(f['panel'])}' alt='{esc('Panel: CAD and photo side by side - ' + label, quote=True)}' "
                       f"loading='lazy'></details>")
        pl = (r.registration or {}).get("placement")
        if pl:
            out.append(_place_note(pl))
        out.append("<table><tr><th>#</th><th>Part name (JSON)</th><th>Status</th><th>Confidence</th>"
                   "<th>Outline score (&plusmn; std. error)</th><th>Appearance z</th><th>Why</th><th>Place / size</th></tr>")
        for p in sorted(r.parts, key=lambda q: (_rank(q), q.value)):
            cls = p.status + (" FLAG" if p.placement in _FLAGS else "")
            out.append(f"<tr class='{cls}'><td>{p.value}</td><td>{esc(p.name)}</td>"
                       f"<td class='st'>{p.status.replace('_', ' ').lower()}</td><td>{esc(p.confidence)}</td>"
                       f"<td>{_score(p)}</td>"
                       f"<td>{'' if p.appearance_z is None else p.appearance_z}</td>"
                       f"<td>{esc(p.reason)}</td><td class='pl'>{esc(_place(p))}</td></tr>")
        out.append("</table></section>")
    out.append("</main></body></html>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out))
