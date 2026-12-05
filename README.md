# CAD vs real image: part presence check

Given a photo of a physical assembly, a render of its CAD model from the same viewpoint, a label mask of the CAD parts and a JSON mapping part names to mask values, this tool reports for **every part in the JSON** whether it is **present** or **absent** in the photo. It then draws the result on both images.

- **Problem 1 (working code):** this repository.
- **Problem 2 (architecture for location and dimension checks):** [docs/Problem2_Architecture.md](docs/Problem2_Architecture.md), plus a working single-photo prototype of its location and size checks ([part_presence/placement.py](part_presence/placement.py), see [below](#problem-2-prototype-location-and-size)).
- **Evaluation beyond the supplied cases:** a benchmark of scenarios that did not exist while the method was developed ([benchmark/RESULTS.md](benchmark/RESULTS.md)).

## Results on the supplied data

| Case / image | What was changed in the photo | Detected as absent | Correct |
|---|---|---|---|
| TestCase1 / BG_00 | nothing (reference photo) | none | yes |
| TestCase1 / BG_00_TestImage | top-right nut and washer painted out | #10 large_washer_1, #24 hex nut …1.021 | yes |
| TestCase1 / BG_00_TestImage2 | top-right nut re-pasted (pixelated, still there) | none | yes |
| TestCase1 / BG_00_TestImage3 | top-left nut scribbled over, washer kept | #25 hex nut …1.017 | yes |
| TestCase2 / BG_00 | two top bolts on the plate removed (bare holes) | #30 Bolts_M8_2, #31 Bolts_M8_1 | yes |

64 of 64 judged part decisions are correct: 5 of 5 missing parts found, no false alarms. `python evaluate.py` reproduces this against [data/ground_truth.json](data/ground_truth.json). I labelled that file by eye from the photos.

**Honest caveat:** the thresholds were chosen on these same five images, so 64/64 means "works on the supplied cases", not a measured accuracy. The [held-out benchmark](#benchmark-on-held-out-scenarios) is the measurement, and it shows where the method breaks. Three parts sit close to a threshold and are flagged *low confidence* (`?`) in the output:

- #30 in TestCase2, absent (outline score 0.24 against a threshold of 0.30),
- the scribble case #25, absent (appearance z = 3.75 against a threshold of 3.0),
- #16 M8_nuts_3 in two TestCase1 photos, present (outline score 0.36–0.37). It is a small nut seen side-on inside the box, so little of its outline is visible.

The margins are not razor-thin: every decision on the five photos stays correct for an outline threshold anywhere in 0.24–0.35 (default 0.30) and an appearance threshold in 2.1–3.7 (default 3.0). `python evaluate.py` prints this sweep.

Some parts are reported **not visible**: 18 of 32 in TestCase1, 24 of 32 in TestCase2. In the CAD mask these parts are hidden behind other parts. All that's left of them is scattered 1-pixel speckle that the renderer leaks through. No single photo from this viewpoint can confirm or deny them, so the tool says so instead of guessing.

## Output

For each real image, `outputs/<case>/` contains:

| File | Shows |
|---|---|
| `<image>_cad_annotated.jpg` | **1.** parts on the CAD image: green outline = present in the photo, red dashed outline with hatching = absent, amber = present but in the wrong place or of the wrong size |
| `<image>_real_annotated.jpg` | **1.** the same on the real photo |
| `<image>_absent_only.jpg` | **2.** only the absent parts, highlighted on the photo |
| `<image>_panel.jpg` | CAD and photo side by side, with the status of every part in the JSON |
| `<image>_results.json` | per part: status, confidence, reason, scores, location in the photo, and the place / size verdict with its measurements |

`outputs/summary.csv` lists every decision. `outputs/report.html` puts everything on one page, missing parts first.

How to read the images:

- Both views are cropped to the assembly and use the same colours.
- Absent parts differ from present ones by **pattern as well as colour** (dashed outline, hatched fill), so the result survives greyscale printing and red-green colour blindness. Tag colours meet WCAG AA contrast for white text.
- A part in the wrong place or of the wrong size is amber: a solid outline where it was found, a dashed outline where the CAD puts it, an arrow between them, and the measurement in its tag ("MOVED 48 PX", "SIZE 80 %").
- Each tag gives the part's pixel value from the JSON (`#24`); absent parts also carry the name, shortened in the middle so the distinguishing suffix stays visible. A thin leader line joins a tag that had to move away from its part.
- `?` after a tag means low confidence.
- The panel lists judged parts (absent first, then wrong place or size), with a place / size column, then one line naming the parts that are hidden in this CAD view.

![example](outputs/TestCase1/BG_00_TestImage_panel.jpg)

## How to run

Python 3.9+.

```powershell
pip install -r requirements.txt
```

All cases under `data/` (one folder per case):

```powershell
python run.py --data data --out outputs
```

One image with explicit files (the naming from the task, `<>_Real.jpeg` etc., works too):

```powershell
python run.py --real part_Real.jpeg --cad part_CAD.png --mask part_Mask.png --json part_PartNamesToPixelMap.json --out outputs/single
```

Score against the ground truth (exit code 1 if any decision is wrong):

```powershell
python evaluate.py --out outputs
```

Settings live in `part_presence.detector.Config`. Override any of them with a JSON file:

```powershell
python run.py --data data --out outputs --config settings.json
```

where `settings.json` is for example `{"outline_threshold": 0.28, "appearance_z": 3.5}`. Unknown keys are rejected.

Inputs are checked before any work starts. The run stops with a short `Input problem: ...` message (exit code 2) when the JSON has two parts with the same pixel value, a value of 0, or no parts; when the mask is colour-coded (several channels with different values) rather than holding the pixel value; or when none of the JSON values occur in the mask. Mask values that are missing from the JSON, and a CAD image or mask whose aspect ratio differs from the photo, are reported as warnings in the results JSON and the HTML report.

Tests:

```powershell
pip install -r requirements-dev.txt
```

```powershell
python -m pytest -m "not slow"
```

```powershell
python -m pytest
```

The fast tests cover input parsing and validation, an end-to-end synthetic scene (a plate with five nuts, one left out of the shifted, recoloured "photo"), and the place / size check on synthetic scenes with a moved part, a resized part and a wrong nut size. The slow test runs the five supplied photos against the ground truth (about 2 min).

Benchmark (about 23 minutes on 6 cores; `--quick` for a short run):

```powershell
python benchmark/run_benchmark.py
```

A case folder is found automatically if it contains a CAD image (`*_CAD.*` or `FG_*`), a mask (`*Mask*`), a JSON file, and one or more real photos (`*_Real.*` or `BG_*`). The JSON may be `{"<mask>": [{"Name", "StencilValue"}, ...]}`, a plain list of such entries, or `{"part name": value}`. The mask value may sit in a grey image or in one colour channel; in the supplied data it is the red channel.

Runtime is about 20 s per 12 MP photo on a laptop CPU (images are processed at 1800 px on the longest side): about 9 s for the presence check and 11 s for the place / size check. `{"check_placement": false}` in a `--config` file skips the latter. No GPU and no trained model are needed.

## How it works

The render and the photo look very different: dark textured metal on black versus bright zinc plating on a patterned bedsheet. Comparing colours or using feature matchers between the two is unreliable. What they share is **geometry**: where the boundaries of each part are. The method is built on that.

1. **Clean the mask.** Each part's mask gets a morphological opening and loses components smaller than about 0.005 % of the image. This strips the anti-aliasing speckle. Parts with nothing left are *not visible* in this view.

2. **Work out which outline belongs to which part.** A nut sits on a washer that sits on the box. The edge between nut and washer exists because the nut is there, so it counts as evidence for the nut, not the washer. A part is treated as lying on top of another when most of its surrounding ring lies on that other part. Each part keeps only the outline it draws itself.

3. **Align the CAD view to the photo** with a similarity transform (shift, scale, small rotation). The fit maximises how many outline points land on photo edges of the same orientation (oriented chamfer matching), coarse to fine. Intensity-based alignment (ECC) does not converge here because of the domain gap.

4. **Cue A, outline evidence.** For each part, search a small shift (±4 % of its size) and a small rotation. How much rotation depends on the part's shape: a small part that looks the same when turned 30° (a hex nut, a bolt head, measured from its own mask) may be turned ±30°, because real nuts sit at any angle on their bolts. Other small parts get ±10° for perspective differences, and large parts ±2°. Letting an asymmetric part turn freely would let it fit unrelated edges. Score the fraction of outline points where the photo has an edge of matching orientation that also **peaks on the outline**: it must be stronger than the edges a little to either side. That last condition rejects a bare bolt hole, whose rim sits inside the expected hexagon, and generic texture.

5. **Cue B, sibling appearance.** Copies of the same part type, such as the five front nuts or the five washers, look alike in the photo when they are really there. Parts are grouped by name with the trailing index stripped (`large_washer_3` → `large_washer`) and by similar visible size. For each part, a robust z-score (median and MAD, with minimum spreads so near-identical siblings do not inflate small differences) compares its colour, contrast and edge density with its siblings. This runs in two passes: first against the whole group, then against only the siblings that were not outliers in the first pass. A missing or damaged copy therefore cannot spoil the reference for the others. This catches what cue A cannot: clutter (a scribble) dense enough to fake an outline.

6. **Decide.**
   - Outline score < 0.30 → **absent**.
   - Otherwise, appearance z > 3 (and outline score < 0.70) → **absent**.
   - Otherwise → **present**.
   - Parts near a threshold, or small in the view, are marked low confidence.

## Problem 2 prototype: location and size

[part_presence/placement.py](part_presence/placement.py) implements the single-photo part of the [Problem 2 design](docs/Problem2_Architecture.md). For every small present part it:

1. **Measures** where the part's outline actually sits and how big it is, by searching its CAD outline over offset, rotation and size against the photo's oriented edges (the size sweep uses a sharp edge map, so a few percent matter).
2. **Removes shared drift.** A 2-D alignment cannot absorb the perspective of a 3-D assembly, so neighbouring parts drift together. A robust partial-affine fit over all parts (least median of squares) takes that out; each part's *residual* offset is what is judged. Each part's size is compared with the median size of its sibling copies, which cancels shared biases too.
3. **Estimates its own uncertainty from the photo:** the spread of the residuals of all parts (Rayleigh 99 % radius) and of the sibling size deviations.
4. **Decides:** `OK`, `MISPLACED` (residual above 15 % of the part's size), `WRONG_SIZE` (outside ±8 % of its siblings, at least 2 px on the radius, and fitting clearly better there than anywhere within tolerance), or `CANNOT_JUDGE` when the uncertainty is above the tolerance. A part not found at its CAD position is looked for up to 1.2 part sizes away and, if found there, reported present but `MISPLACED` instead of missing.

**On the supplied photos it reports CANNOT_JUDGE for every part, and that is the correct answer.** After alignment, correctly fitted nuts and washers still scatter around their CAD positions by 26–45 % of their size (99 % radius, per photo), against a 15 % tolerance, and the sizes of identical nuts are uncertain by ±8–26 %. The CAD renders were not made from the photos' exact camera pose, and parts that stand proud of the plate shift with viewpoint. A tool that reported MISPLACED or OK here would be guessing. This is the measured argument for the camera pose and re-render step in the design.

**Where the CAD view matches the camera, it works.** On 20 held-out synthetic scenes per edit type (random seeds never used while building it), it flags 40 of 40 parts moved by 0.6 × the washer size and 38 of 40 moved by 0.3 ×, 75 of 80 resized parts and 17 of 20 nuts of the wrong size, with no false flag on 1,600 unchanged part checks. The median measurement error is 1 px for offsets and 2.5–4.3 % for sizes. Details in the [benchmark](#benchmark-on-held-out-scenarios).

![placement example](benchmark/examples/synthetic__seed100__move_large.jpg)

## Benchmark on held-out scenarios

[benchmark/](benchmark/) builds 239 scenarios that did not exist while the thresholds were chosen, runs the full pipeline on each, and scores every part. No setting was changed after seeing the results. Full table and every single miss: [benchmark/RESULTS.md](benchmark/RESULTS.md).

- **Synthetic scenes** (seeds 100–119; seeds 3, 5 and 7 were used during development): a plate with washers and nuts, rendered once as a flat "CAD" view and once as a noisy, shifted, recoloured "photo" with one edit.
- **Edits of the supplied photos:** a part removed by inpainting, moved by 0.6 × its size, or resized to 80 % / 125 %; and nine global degradations of every photo (blur, noise, JPEG quality 30, darker, brighter, low contrast, colour cast, 1.5° rotation, half resolution).

| Scenarios | Edited parts flagged | Exact verdict | Unedited parts: wrong presence | Unedited parts: false place / size flag |
|---|---|---|---|---|
| Synthetic, nothing changed (20) | – | – | 0/260 | 0/260 |
| Synthetic, washer + nut removed (20) | 40/40 | 40/40 | 0/220 | 0/220 |
| Synthetic, moved 0.3 × washer size (20) | 38/40 | 36/40 | 0/220 | 0/220 |
| Synthetic, moved 0.6 × washer size (20) | 40/40 | 40/40 | 0/220 | 0/220 |
| Synthetic, washer + nut scaled 80 % / 120 % (40) | 75/80 | 64/80 | 0/440 | 0/440 |
| Synthetic, nut alone scaled 80 % (20) | 17/20 | 17/20 | 0/240 | 0/240 |
| Supplied photos, global degradation (45) | – | – | 17/576 (3 %) | 1/576 |
| Supplied photos, part removed by inpainting (17) | 10/17 | 8/17 | 3/197 | 3/197 |
| Supplied photos, part moved (3) | 0/3 | 0/3 | 4/27 | 1/27 |
| Supplied photos, part resized (34) | 8/34 | 0/34 | 2/394 | 1/394 |

*Flagged* = reported absent, misplaced or wrong size, so an operator would look at it.

What this says:

- **The method is sound when the CAD view matches the camera.** Every removal is found, moves and size errors are measured to about a pixel, and nothing unchanged is flagged.
- **On real photos it is a presence checker, not yet a placement checker.** With the supplied CAD views the place / size check says CANNOT_JUDGE (by design, see above). Moved parts are therefore missed (0/3): a part moved by 0.6 × its size still overlaps its CAD outline enough to pass. Resized parts are caught only when the change destroys the outline (8/34).
- **Inpainted washers under a nut are not caught** (#6–#9 in TestCase1, 0/4). The inpainting removes the washer ring, but the nut on top stays and its edge lines up with the washer's inner outline, which keeps the outline score above the threshold (0.39 for #6). Inpainting is also a gentler test than a real empty spot: it leaves no hole, no shadow and no thread.
- **Heavy blur is the main robustness gap.** Of the 17 wrong presence decisions under global degradation, 12 come from blur (Gaussian, σ = 0.3 % of the image size, about 5 px at the 1800 px work scale). In 11 of them a small part loses its outline and turns absent: the side-on nuts #16, #27 and #32, two washers and one bolt. The scribbled nut #25 is missed under the darker, low-contrast and blurred versions of its photo. Noise costs two decisions (#16), JPEG quality 30 one false "misplaced".
- **TestCase2 has few judged parts, which makes the location check fragile there.** When an edit removes or changes one bolt, the remaining parts sometimes agree well enough that location becomes judgeable. The relocation search then finds the two truly missing bolts (#30, #31) as "present, misplaced / wrong size". They are still flagged for an operator, but with the wrong verdict.

The first things to fix are a pose-corrected CAD render (Problem 2, step 1), which turns CANNOT_JUDGE into real verdicts, and labelled photos of really missing parts instead of inpainted ones.

## Limitations

- **One viewpoint.** Parts hidden in the CAD view cannot be judged. A second camera angle would cover them.
- **Assumes the CAD render was made from roughly the photo's viewpoint**, as in the supplied data. The alignment corrects a few percent of shift and scale and about 2° of rotation, not an arbitrary view.
- **The sibling cue needs at least three copies of a part type** (two clean peers in the second pass). A unique part relies on outline evidence alone.
- **Thresholds were tuned on the five supplied images.** The held-out benchmark confirms them on synthetic scenes and edited photos, but more labelled photos with really missing parts are the first thing to add.
- **Heavy blur** (a badly focused photo) makes small nuts lose their outline and be reported absent. See the benchmark.
- **A part replaced by a similar-looking wrong part** (for example a smaller nut) passes the presence check. The place / size prototype catches it only when the photo supports size measurements, which the supplied photos do not (see below).
- **The place / size check works in photo pixels and part-size fractions**, not mm, because there is no camera calibration. Out-of-plane errors (a bolt not tightened) are invisible in one photo.

## Layout

```
run.py                     command-line entry point
evaluate.py                compares outputs with data/ground_truth.json
part_presence/
  io_utils.py              loading images / masks / part JSON, case discovery
  masks.py                 mask cleaning, outlines, normals, occlusion order
  edges.py                 colour gradients and orientation-binned edge maps
  registration.py          CAD-to-photo alignment (oriented chamfer)
  detector.py              presence pipeline, decision logic, result types
  outline.py               scoring a part's outline against the photo at a pose
  appearance.py            sibling appearance consistency
  placement.py             Problem 2 prototype: location and size check with uncertainty
  visualize.py             annotated images and panels
  report.py                JSON / CSV / HTML output
tests/                     input validation, synthetic end-to-end, place / size, regression on data/
benchmark/                 held-out scenarios (scenes.py), runner, RESULTS.md, example images
data/                      supplied test cases + ground_truth.json
outputs/                   generated results
docs/                      Problem 2 architecture (markdown + diagram)
```
