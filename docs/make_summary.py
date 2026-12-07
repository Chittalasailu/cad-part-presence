"""Builds docs/Summary.pdf, a one-page summary for reviewers.

    python docs/make_summary.py

Numbers are copied from evaluate.py and benchmark/RESULTS*.md; update them here if those change.
"""
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "Summary.pdf")

INK, MUTED, RULE, HEAD = colors.HexColor("#1a1a1a"), colors.HexColor("#555555"), colors.HexColor("#cccccc"), \
    colors.HexColor("#f0f0f0")
body = ParagraphStyle("body", fontName="Helvetica", fontSize=8.2, leading=10.4, textColor=INK, alignment=TA_LEFT)
small = ParagraphStyle("small", parent=body, fontSize=7.4, leading=9.2, textColor=MUTED)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=8, bulletIndent=0, spaceBefore=0.6)
h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=13.5, leading=16)
h2 = ParagraphStyle("h2", parent=body, fontName="Helvetica-Bold", fontSize=9.4, leading=12, spaceBefore=5,
                    spaceAfter=1.5)
cell = ParagraphStyle("cell", parent=body, fontSize=7.4, leading=9)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")


def bullets(items):
    return [Paragraph(t, bullet, bulletText="•") for t in items]


def table(rows, widths, header=True):
    data = [[Paragraph(str(c), cellb if (header and i == 0) else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    style = [("GRID", (0, 0), (-1, -1), 0.4, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
             ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), HEAD))
    t.setStyle(TableStyle(style))
    return t


def picture(rel, height):
    path = os.path.join(ROOT, rel)
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    return Image(path, width=height * w / h, height=height)


def build():
    W = A4[0] - 28 * mm
    doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm, topMargin=10 * mm,
                            bottomMargin=10 * mm, title="CAD vs real image: part presence check, summary",
                            author="Chittala Sailu", subject="Problem 1 code and Problem 2 architecture")
    s = []
    s.append(Paragraph("CAD vs real image: part presence check", h1))
    s.append(Paragraph("Summary for reviewers &middot; Chittala Sailu &middot; December 2026 &middot; "
                       "code, data and full write-up: github.com/Chittalasailu/cad-part-presence (README.md)", small))
    s.append(Spacer(1, 3))

    s.append(Paragraph("Task", h2))
    s.append(Paragraph(
        "Input: a photo of an assembly, a render of its CAD model from about the same view, a label mask of the CAD "
        "parts and a JSON list of part names. <b>Problem 1:</b> decide for every part in the JSON whether it is "
        "present or absent in the photo, and highlight the result on both images. <b>Problem 2:</b> design how to "
        "check that present parts are in the right place and of the right size.", body))

    s.append(Paragraph("Problem 1: method", h2))
    s.append(Paragraph(
        "The render and the photo look nothing alike (dark textured metal on black against bright zinc plating on "
        "a patterned sheet), so the method compares geometry, not colour.", body))
    s += bullets([
        "Clean the mask, and give each part only the outline it draws itself (a nut's edge is evidence for the nut, "
        "not for the washer under it).",
        "Align the CAD view to the photo with a similarity transform fitted by oriented chamfer matching.",
        "<b>Outline cue:</b> the fraction of a part's outline where the photo has an edge of the same orientation "
        "that peaks on the outline. A bare bolt hole, whose rim lies inside the expected hexagon, does not count. "
        "Absent below 0.30.",
        "<b>Appearance cue:</b> copies of the same part look alike; a copy that stands out from its siblings "
        "(robust z above 3) is absent unless its outline is overwhelming. This catches a scribble over a nut.",
        "<b>Confidence:</b> every score has a standard error, widened by the blur measured in the photo's worst "
        "direction. Decisions near a threshold are marked “?”. Parts hidden in the CAD view are reported "
        "“not visible” instead of guessed.",
    ])

    s.append(Paragraph("Problem 1: results on the supplied data", h2))
    s.append(table([
        ["Image", "What was changed in the photo", "Reported absent", "Correct"],
        ["TestCase1 / BG_00", "nothing (reference)", "none", "yes"],
        ["TestCase1 / TestImage", "top-right nut and washer painted out", "#10 washer, #24 nut", "yes"],
        ["TestCase1 / TestImage2", "top-right nut re-pasted (still there)", "none", "yes"],
        ["TestCase1 / TestImage3", "top-left nut scribbled over", "#25 nut", "yes"],
        ["TestCase2 / BG_00", "two top bolts removed (bare holes)", "#30, #31 bolts", "yes"],
    ], [33 * mm, 62 * mm, 34 * mm, 14 * mm]))
    s.append(Spacer(1, 2))
    s.append(Paragraph(
        "64 of 64 judged decisions correct, 5 of 5 missing parts found, no false alarms. The thresholds were chosen "
        "on these images, so this shows the method works on them; the benchmark below is the measurement.", body))
    s.append(Spacer(1, 3))
    imgs = Table([[picture("outputs/TestCase1/BG_00_TestImage_real_annotated.jpg", 37 * mm),
                   picture("outputs/TestCase2/BG_00_real_annotated.jpg", 37 * mm)]], hAlign="LEFT")
    imgs.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                              ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    s.append(imgs)
    s.append(Paragraph("Output on the photo: green = present, red dashed and hatched = absent. Left: TestCase1 "
                       "TestImage (nut and washer painted out). Right: TestCase2 (two bolts removed).", small))

    s.append(Paragraph("Problem 2: location and size", h2))
    s.append(Paragraph(
        "<b>Design</b> (docs/Problem2_Architecture.md): estimate the camera pose (fiducials on the fixture, or "
        "model-based pose fitting), re-render the CAD from that pose, locate each visible part and its features, "
        "remove shared drift, estimate the measurement uncertainty from the photo, and decide OK, MISPLACED, "
        "WRONG_SIZE or CANNOT_JUDGE against tolerances, in mm once the scale is known. <b>Prototype</b> "
        "(part_presence/placement.py) runs the single-photo part of it: it measures offset and size per part, "
        "predicts each part's position from the others with a drift model chosen by cross-validation, and judges a "
        "part type only when its copies measure precisely enough.", body))
    s += bullets([
        "Where the CAD view matches the camera (synthetic scenes, blind seeds): 80 of 80 moved parts flagged, "
        "offsets measured to 1–2 px and sizes to about 3 %, no false flag on untouched parts.",
        "On the supplied photos: washers are located to ±9–15 % and judged; nuts and bolts scatter "
        "±30–60 % of their size because the render was not made from the photo's exact camera pose, so "
        "they are reported CANNOT_JUDGE. This is the measured case for the pose and re-render step.",
    ])

    s.append(Paragraph("Evaluation beyond the supplied cases", h2))
    s.append(table([
        ["Benchmark (benchmark/RESULTS*.md)", "Result"],
        ["Five rounds, about 230 scenarios each; rounds 1, 3, 4 and 5 run blind",
         "every miss and false alarm is listed in the results files"],
        ["Synthetic scenes: removed and moved parts", "all found since round 2 (round 1: 78 of 80 moves); no false "
         "flag on untouched parts in any round"],
        ["Supplied photos with a part painted out", "19 of 22 found (misses: side-on parts with little outline)"],
        ["Supplied photos under blur, noise, JPEG, lighting, rotation", "1–6 % of decisions wrong, depending "
         "on the degradation set"],
        ["Confidence flag, blind round 5", "28 of 35 wrong presence decisions carried “?”"],
    ], [86 * mm, W - 86 * mm]))

    s.append(Paragraph("Limits and what would remove them", h2))
    s += bullets([
        "Moved parts in the real photos are missed (0 of 3), and nuts and bolts cannot be checked for place and "
        "size there. Needs the 3D model or the camera pose, to render the CAD from the photo's viewpoint.",
        "All missing-part tests beyond the five photos use software-edited images; painted-out side bolts can "
        "still pass. Needs a few real photos with parts removed or moved on purpose.",
        "One viewpoint: parts hidden in the CAD view are not judged. A second camera angle would cover them.",
    ])
    s.append(Spacer(1, 3))
    s.append(Paragraph(
        "<b>Reproduce:</b> pip install -r requirements.txt (pinned versions) &middot; python run.py &middot; "
        "python evaluate.py &middot; python -m pytest (31 tests). GitHub Actions runs all of these and a short "
        "benchmark on every push.", small))
    doc.build(s)
    return OUT


if __name__ == "__main__":
    print(build())
