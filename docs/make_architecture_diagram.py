"""Draws docs/architecture.png (Problem 2 high-level architecture)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

C_IN, C_GEO, C_PER, C_MEAS, C_DEC, C_OUT = "#dbeafe", "#e0e7ff", "#dcfce7", "#fef3c7", "#fee2e2", "#f1f5f9"

fig, ax = plt.subplots(figsize=(17, 12.5))
ax.set_xlim(0, 174)
ax.set_ylim(0, 125)
ax.axis("off")


def box(x, y, w, h, title, lines, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                fc=color, ec="#334155", lw=1.3))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=11.5, weight="bold", color="#0f172a")
    ax.text(x + 1.6, y + h - 7.2, "\n".join(lines), ha="left", va="top", fontsize=9.2, color="#1e293b",
            linespacing=1.35)


def arrow(x1, y1, x2, y2, label=None, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, lw=1.4,
                                 color="#475569", connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.2, label, fontsize=8.5, color="#475569", ha="center",
                style="italic")


ax.text(85, 122, "Problem 2: verifying location and dimensions of parts against CAD",
        ha="center", fontsize=16, weight="bold", color="#0f172a")

box(2, 90, 32, 26, "1. Inputs", [
    "3D CAD assembly (STEP/mesh):",
    "  part tree, nominal poses,",
    "  nominal dims, tolerances",
    "Real images, 1..N views",
    "  (optional depth / stereo)",
    "Calibrated camera intrinsics",
    "Part map: name <-> id"], C_IN)
box(40, 90, 40, 26, "2. Camera pose + metric scale", [
    "Fiducials (ArUco/ChArUco) on the fixture,",
    "or model-based pose: render-and-compare,",
    "edge/silhouette alignment of the CAD",
    "Output: camera pose T(cam <- assembly),",
    "mm per pixel at every image point,",
    "pose uncertainty (covariance)"], C_GEO)
box(86, 90, 40, 26, "3. Render the expected scene", [
    "Render the CAD at the estimated pose:",
    "  per-part masks (as in today's data),",
    "  depth map, visible edges,",
    "  2D projections of part keypoints",
    "  (hole centres, corners, axes)",
    "Visibility / occlusion per part"], C_GEO)
box(132, 90, 36, 26, "4. Find each part in the photo", [
    "Presence gate (Problem 1 module)",
    "Instance segmentation + keypoints",
    "  (Mask R-CNN / YOLO-seg, or SAM",
    "  prompted with the rendered ROI)",
    "Trained on synthetic renders with",
    "domain randomisation + a few real"], C_PER)

box(86, 63, 76, 21, "5a. Location check (per part)", [
    "Refine each part's pose locally: oriented chamfer / edge alignment in 2D, ICP on depth",
    "Deviation = measured - nominal pose in the assembly frame: dx, dy, dz (mm), rotation",
    "Relative checks that cancel camera error: bolt-to-bolt pitch, hole-to-edge distance",
    "Multi-view triangulation for out-of-plane errors (one photo sees in-plane shifts only)"], C_MEAS)
box(86, 36, 76, 21, "5b. Dimension check (per part)", [
    "Sub-pixel edges in the part ROI; fit circles (washer OD/ID), hexagons (across flats), lines",
    "Back-project to mm with camera model + depth, or fit primitives to the point cloud",
    "Scale-free fallback: ratios to a reference part of known size",
    "Compare with nominal dimensions from the CAD model / PMI"], C_MEAS)
box(40, 36, 40, 48, "6. Tolerance & decision", [
    "Per-feature tolerance from CAD / GD&T",
    "Propagate camera-pose and pixel",
    "  uncertainty into each measurement",
    "",
    "Verdict per part:",
    "  OK",
    "  MISSING",
    "  MISPLACED (location out of tol.)",
    "  WRONG SIZE (dimension out of tol.)",
    "  CANNOT JUDGE (hidden, or",
    "    uncertainty > tolerance)",
    "",
    "Rules for wrong-part substitution",
    "  (e.g. M8 nut where M10 expected)"], C_DEC)
box(2, 36, 32, 48, "7. Outputs", [
    "Overlays: expected vs",
    "  measured outline,",
    "  deviation arrows,",
    "  colour by verdict",
    "",
    "Per-part table: verdict,",
    "  dx/dy/dz, rotation,",
    "  measured vs nominal",
    "  dims, confidence",
    "",
    "JSON / CSV to MES / QA",
    "Images kept for audit",
    "Review screen for",
    "  low-confidence parts"], C_OUT)
box(2, 4, 160, 22, "8. Feedback loop and operations", [
    "Operator verdicts on reviewed parts become labelled data  ->  retrain segmentation / keypoint models, recalibrate thresholds",
    "Monitor drift: camera moved, lighting changed, new CAD revision  ->  re-run calibration, re-render expected scene",
    "Version CAD revision + model weights + thresholds together so every verdict is traceable"], C_OUT)

arrow(34, 103, 40, 103)
arrow(80, 103, 86, 103)
arrow(126, 103, 132, 103)
arrow(104, 90, 104, 84.6, "nominal geometry")
arrow(146, 90, 146, 84.6, "ROIs, masks, detections")
ax.text(124, 59.5, "5b uses the same inputs as 5a", fontsize=8.5, color="#475569", ha="center", style="italic")
arrow(86, 73, 80.6, 68)
arrow(86, 46, 80.6, 52)
arrow(40, 60, 34.6, 60)
arrow(18, 36, 18, 26.6)
arrow(162.5, 15, 166, 89.4, None, rad=0.25)
ax.text(164.6, 50, "retrain / recalibrate", rotation=90, fontsize=8.5, color="#475569", va="center", style="italic")

ax.text(85, 0.5, "Blue: inputs   Indigo: geometry   Green: perception   Amber: measurement   "
        "Red: decision   Grey: output / operations", ha="center", fontsize=9, color="#475569")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "architecture.png")
fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
print(out)
