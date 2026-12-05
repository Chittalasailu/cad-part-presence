# Problem 2: checking that parts are in the right place and the right size

Problem 1 answers "is the part there?". Problem 2 adds two questions for every part that is there:

- **Location:** is it where the CAD model puts it, within tolerance?
- **Dimensions:** is it the size the CAD model says, within tolerance? This also catches a wrong part fitted in the right place, e.g. an M8 nut where an M10 belongs.

Both questions are measurements, not classifications. So the design is built around two things the presence check can do without: **metric scale** (how many mm a pixel is worth at each point) and **measurement uncertainty** (how sure we are of each number).

![Architecture](architecture.png)

## 0. Working prototype in this repository

The full design needs a calibrated camera and the 3-D CAD model. The supplied data has neither, so the repository contains the part of the design that works from one photo and one pre-rendered CAD view: [part_presence/placement.py](../part_presence/placement.py). It runs after the presence check (switch it off with `{"check_placement": false}` in a `--config` file).

| Design step | What the prototype does |
|---|---|
| 5a.1 local pose refinement | Searches each present part's CAD outline around its CAD position for the best offset and size, on the same oriented-edge evidence as the presence check, then refines the size on a sharp edge map. Offsets and sizes are the centres of the score plateau, so the edge tolerance does not bias them. |
| 5a.3 relative checks | Predicts each part's position from the *other* measured parts (leave-one-out, its own family left out) and reports the residual. Three drift models (similarity, full affine, local weighted median); per part type the one with the smallest leave-one-out error is used, which is cross-validation. Perspective that a 2-D alignment cannot absorb moves neighbouring parts together, and the model removes it. A single displaced part does not drag it, and leaving the part out stops a few parts from fitting themselves perfectly. A part mounted on another (a nut on its washer) is checked against that part, and a nut whose washer is misplaced is misplaced with it. |
| 5b.3 scale-free size check | Compares each part's measured size with the median of its sibling copies (same part type), which also cancels shared biases. Parts without siblings are compared with the CAD size. |
| 6 uncertainty and CANNOT JUDGE | Estimates the measurement uncertainty from the photo itself, **per part type**: the spread of the location residuals of its copies (Rayleigh 99 % radius) and of their size deviations. A flat washer ring measures sharply, a nut with a bolt tip and an arbitrary turn does not, so pooling them would let the worst type decide for all. A type with fewer than three measured copies, or an uncertainty above the tolerance, gets CANNOT_JUDGE instead of a guess. |
| 6 verdicts | OK, MISPLACED (residual above 15 % of the part's size), WRONG_SIZE (size outside ±8 % of its siblings, at least 2 px on the radius, and fitting clearly better there than at any size within tolerance), CANNOT_JUDGE. A part that is not at its CAD position is searched for up to 1.2 part sizes away; if it is found there (outline match, not on another part, looks like its siblings), it is reported present but MISPLACED rather than missing. |

What it shows on the data:

- **Supplied photos: judged where the photo supports it, CANNOT_JUDGE elsewhere.** The washers are located to ±9–15 % and sized to ±2–11 %, so in three of the four TestCase1 photos all of them get a verdict (all OK). The nuts scatter by ±32–60 %, even relative to the washer they sit on, because the CAD renders were not made from the photo's exact camera pose and the real nuts show bolt tips that the CAD view lacks. They are not judged, and neither is TestCase2, which has only two copies of each bolt type. This is the measured case for section 2: without the camera pose and a re-render, single-photo placement checks cannot reach a 15 % tolerance for every part.
- **Synthetic scenes where the CAD view matches the camera** (other colours, lighting, noise, randomly turned nuts, a perspective tilt): on 20 scenes per edit type with seeds never used during development, it flags 80 of 80 moved parts, 73 of 80 resized parts and 14 of 20 wrong-size nuts, with no false flag on 1,600 unchanged part checks and a median offset error of 1–1.6 px. Full numbers, every miss, and the earlier rounds: [benchmark/RESULTS_fresh.md](../benchmark/RESULTS_fresh.md) and the README.

## 1. Inputs

| Input | Why it is needed |
|---|---|
| 3D CAD assembly (STEP or mesh) with the part tree | Nominal pose of every part, nominal dimensions, and the ability to re-render the scene from any camera pose. A single pre-rendered image (as in the Problem 1 data) is not enough to measure in mm. |
| Tolerances (GD&T/PMI from CAD, or a tolerance table) | Turns a measurement into OK / NOT OK. |
| Real images, one or more views; depth or stereo if available | One photo only measures shifts in the image plane. A second view or a depth sensor is needed for out-of-plane errors (a bolt not fully tightened, a plate tilted). |
| Calibrated camera intrinsics | Lens distortion and focal length are needed to turn pixels into mm. |
| Part map (name ↔ id) | Same JSON as in Problem 1. |

## 2. Camera pose and metric scale

We need the camera pose relative to the assembly, `T(cam ← assembly)`. There are two ways to get it, in order of preference:

1. **Fiducials on the fixture** (ChArUco board or ArUco markers at known positions). This is robust, sub-pixel accurate, and independent of the part's own state. It's the right choice on a production line.
2. **Model-based pose estimation** when fiducials are not possible. Render the CAD, then align the silhouette and edges to the photo. The Problem 1 code already does this in 2D with a similarity transform fitted by oriented chamfer matching. The 3D version optimises six pose parameters instead of four, and can be started from a learned pose estimator.

The output also carries a **pose covariance**. An error of 0.2° in camera rotation moves a part 1 m away by about 3.5 mm. That has to be known before deciding that a 2 mm offset is a defect.

**Accuracy budget (example):** a 12 MP camera covering a 400 mm field of view gives about 0.1 mm per pixel. With sub-pixel edge fitting (≈0.1–0.2 px), dimensions down to about 0.05 mm are reachable in-plane. Tolerances tighter than that call for a closer camera, telecentric optics, or a measuring probe rather than vision.

## 3. Render the expected scene

With the pose known, render the CAD from exactly that viewpoint:

- per-part masks (what Problem 1 receives as the mask image),
- a depth map and the visible edges,
- 2D projections of measurable features: hole centres, hex corners, washer centres, plate corners, axis points,
- a visibility flag per part and per feature. A feature hidden in this view gets CANNOT JUDGE, not a guess.

## 4. Find each part in the photo

- **Presence gate:** the Problem 1 module. MISSING parts stop here.
- **Instance segmentation plus keypoints** for the parts that are present. Two options: a detector such as Mask R-CNN or YOLO-seg trained per part type, or a promptable segmenter (SAM-style) prompted with the box or mask rendered in step 3.
- **Training data:** synthetic renders of the CAD under randomised lighting, materials, backgrounds and camera poses (domain randomisation). Then fine-tune on a small set of labelled real images. The CAD gives perfect labels for free; real photos close the appearance gap seen in this data (dark render vs bright zinc-plated fasteners).

## 5a. Location check

For each present part:

1. **Refine its pose locally.** In 2D, run the oriented-chamfer search from Problem 1, which already returns a residual shift and rotation per part. In 3D, use ICP of the part's CAD mesh against the depth point cloud, or multi-view triangulation of its keypoints.
2. **Express the deviation in the assembly frame:** `dx, dy, dz` in mm and a rotation about each axis. Assembly-frame numbers are what a tolerance refers to; pixel offsets depend on where the camera stands.
3. **Use relative checks where possible**, e.g. the distance between two bolt centres, or hole centre to plate edge. Measured inside one image region, they cancel most of the camera-pose error and are usually what the drawing specifies anyway.

## 5b. Dimension check

For each present part:

1. Extract **sub-pixel edges** inside the part's region and fit the primitive the CAD says it is:
   - a circle or ellipse for washer outer and inner diameter,
   - a hexagon for the across-flats size of a nut,
   - lines or rectangles for plates and slots.
2. **Convert to mm**, either by back-projecting with the camera model and the depth of the part's plane (known from the pose, or measured), or by fitting the primitive directly to the 3D point cloud.
3. If no metric scale is available, fall back to **ratios**. For example, washer OD divided by box width is scale-free and still separates an M8 washer from an M10 washer.
4. Compare with the **nominal dimension from the CAD model**.

## 6. Tolerance and decision engine

Every measurement carries its uncertainty, propagated from camera pose, pixel noise and fit residuals. Each part gets one verdict:

| Verdict | Rule |
|---|---|
| OK | Present; location and dimensions inside tolerance with margin larger than the uncertainty |
| MISSING | Presence gate failed (Problem 1) |
| MISPLACED | Location deviation exceeds tolerance by more than the uncertainty |
| WRONG SIZE | Dimension deviation exceeds tolerance by more than the uncertainty. Matching the measured size against the catalogue of part types also names the wrong part, e.g. "M8 nut found, M10 expected". |
| CANNOT JUDGE | Feature hidden in all views, or uncertainty larger than the tolerance. The part goes to an operator, not to a silent pass. |

## 7. Outputs

- Overlay images: the expected outline (rendered) and the measured outline on the photo, deviation arrows scaled up for visibility, and colour by verdict.
- Per-part table: verdict, `dx/dy/dz`, rotation, measured vs nominal dimensions, uncertainty, confidence.
- JSON/CSV for MES or QA systems. Images are stored with the verdicts for audit.
- A review screen for low-confidence and CANNOT JUDGE parts.

## 8. Feedback loop and operations

- Operator decisions on reviewed parts become labelled data, used to retrain the segmentation and keypoint models and to recalibrate thresholds.
- Drift monitoring covers a camera that moved (fiducial reprojection error rises), a lighting change (edge-strength statistics shift) and a new CAD revision (re-render and re-check tolerances).
- The CAD revision, model weights and thresholds are versioned together, so every verdict can be traced back to what produced it.

## How this builds on the Problem 1 code

| Problem 1 component | Role in Problem 2 |
|---|---|
| Mask cleaning, per-part outlines and occlusion order (`masks.py`) | Same, driven by masks rendered at the estimated pose |
| CAD-to-photo alignment by oriented chamfer (`registration.py`) | Starting point for the 6-DoF pose; also a fallback when there are no fiducials |
| Per-part outline search with shift and rotation (`detector.py`, `outline.py`) | Extended with scale in `placement.py` (section 0): 2-D location residuals, sibling-relative sizes and their uncertainty. Add metric scale from the camera pose and it becomes the in-plane location and dimension check. |
| Sibling-appearance check (`appearance.py`) | Extends naturally to size: copies of one part type should also measure alike |
| Present / absent / not-visible verdicts | Become MISSING / (go on to measurement) / CANNOT JUDGE |

## Main risks and how the design handles them

- **Single view, no depth:** only in-plane location and size can be checked. The design flags out-of-plane checks as CANNOT JUDGE instead of passing them.
- **Reflective, plated fasteners:** use polarised or diffuse lighting at the station. Fit to geometry (edges and primitives), not intensity.
- **Occlusion between parts** (nut on washer on plate): the rendered visibility tells which features can be measured. Measure the occluding part's own outline only, as Problem 1 already does.
- **Tolerances tighter than the vision budget:** detected by the uncertainty check and routed to manual or probe measurement.
