"""Writing results: per-image JSON, a CSV of every decision, and an HTML report."""
from __future__ import annotations

import csv
import html
import json
import os
from typing import List, Tuple

from .detector import ABSENT, NOT_VISIBLE, PRESENT, ImageResult


def write_json(result: ImageResult, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2)


def write_csv(rows: List[Tuple[str, str, ImageResult]], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "real_image", "pixel_value", "part_name", "status", "confidence",
                    "outline_score", "appearance_z", "visible_px", "reason"])
        for case, img, r in rows:
            for p in r.parts:
                w.writerow([case, img, p.value, p.name, p.status, p.confidence, p.outline_score,
                            p.appearance_z, p.visible_px_full, p.reason])


_CSS = """
body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f4f5f7;color:#222}
header{background:#1f2933;color:#fff;padding:22px 32px}
header h1{margin:0 0 6px;font-size:22px} header p{margin:0;color:#cbd2d9;font-size:14px}
main{padding:20px 32px;max-width:1500px}
section{background:#fff;border-radius:8px;padding:18px 22px;margin:0 0 26px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
h2{margin:0 0 4px;font-size:19px} .sub{color:#616e7c;font-size:13px;margin-bottom:12px}
.chips span{display:inline-block;padding:4px 10px;border-radius:12px;color:#fff;font-size:13px;margin-right:6px}
.p{background:#3cbe3c}.a{background:#e62828}.n{background:#9aa5b1}
.imgs{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:14px 0}
.imgs img{width:100%;border-radius:4px;border:1px solid #e4e7eb}
.imgs figure{margin:0} figcaption{font-size:12px;color:#616e7c;margin-top:4px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{border-bottom:1px solid #e4e7eb;padding:5px 8px;text-align:left;vertical-align:top}
th{background:#f5f7fa} td.st{font-weight:600}
tr.ABSENT td.st{color:#d21f1f} tr.PRESENT td.st{color:#2f9e2f} tr.NOT_VISIBLE td{color:#8a96a3}
.overview td,.overview th{text-align:center}
"""


def write_html(entries, path: str, title: str = "CAD vs real part presence check") -> None:
    """entries: list of dicts with case, image, result, files (name -> relative path)."""
    out = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
           f"<style>{_CSS}</style></head><body>"]
    out.append(f"<header><h1>{html.escape(title)}</h1><p>Green = part found in the photo &middot; "
               f"Red = part from the CAD model missing in the photo &middot; Grey = hidden in this CAD view, "
               f"cannot be judged from one photo</p></header><main>")

    out.append("<section><h2>Overview</h2><table class='overview'><tr><th>Case</th><th>Real image</th>"
               "<th>Present</th><th>Absent</th><th>Not visible</th><th>Missing parts</th></tr>")
    for e in entries:
        s = e["result"].summary()
        missing = ", ".join(f"#{p.value} {html.escape(p.name)}" for p in e["result"].parts if p.status == ABSENT) or "none"
        out.append(f"<tr><td>{html.escape(e['case'])}</td><td>{html.escape(e['image'])}</td>"
                   f"<td>{s[PRESENT]}</td><td>{s[ABSENT]}</td><td>{s[NOT_VISIBLE]}</td>"
                   f"<td style='text-align:left'>{missing}</td></tr>")
    out.append("</table></section>")

    for e in entries:
        r: ImageResult = e["result"]
        s = r.summary()
        f = e["files"]
        out.append(f"<section><h2>{html.escape(e['case'])} / {html.escape(e['image'])}</h2>"
                   f"<div class='sub'>CAD: {html.escape(os.path.basename(r.cad_path))} &middot; mask: "
                   f"{html.escape(os.path.basename(r.mask_path))} &middot; alignment: "
                   f"{html.escape(r.registration.get('method', ''))}</div>"
                   f"<div class='chips'><span class='p'>Present {s[PRESENT]}</span>"
                   f"<span class='a'>Absent {s[ABSENT]}</span><span class='n'>Not visible {s[NOT_VISIBLE]}</span></div>")
        out.append("<div class='imgs'>"
                   f"<figure><img src='{f['cad_annotated']}'><figcaption>1. Parts on the CAD image "
                   f"(green present, red absent in the photo)</figcaption></figure>"
                   f"<figure><img src='{f['real_annotated']}'><figcaption>1. Parts on the real image</figcaption></figure>"
                   f"<figure><img src='{f['absent_only']}'><figcaption>2. Parts absent in the real image</figcaption></figure>"
                   "</div>")
        out.append("<table><tr><th>#</th><th>Part name (JSON)</th><th>Status</th><th>Confidence</th>"
                   "<th>Outline score</th><th>Appearance z</th><th>Why</th></tr>")
        for p in r.parts:
            out.append(f"<tr class='{p.status}'><td>{p.value}</td><td>{html.escape(p.name)}</td>"
                       f"<td class='st'>{p.status.replace('_', ' ')}</td><td>{p.confidence}</td>"
                       f"<td>{'' if p.outline_score is None else p.outline_score}</td>"
                       f"<td>{'' if p.appearance_z is None else p.appearance_z}</td>"
                       f"<td>{html.escape(p.reason)}</td></tr>")
        out.append("</table></section>")
    out.append("</main></body></html>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out))
