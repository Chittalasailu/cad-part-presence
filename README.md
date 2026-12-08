# CAD vs real image: part presence check

Given a photo of a physical assembly, a render of its CAD model from the same viewpoint, a label mask of the CAD parts and a JSON mapping part names to mask values, this tool reports for **every part in the JSON** whether it is **present** or **absent** in the photo. It then draws the result on both images.

- **Problem 1 (working code):** this repository.
- **Problem 2 (architecture for location and dimension checks):** [docs/Problem2_Architecture.md](docs/Problem2_Architecture.md), plus a working single-photo prototype of its location and size checks ([part_presence/placement.py](part_presence/placement.py), see [below](#problem-2-prototype-location-and-size)).
- **Evaluation beyond the supplied cases:** a benchmark of scenarios that did not exist while the method was developed ([benchmark/RESULTS.md](benchmark/RESULTS.md)).

## At a glance (for a reviewer)

| | |
|---|---|
| **One-page summary** | [docs/Summary.pdf](docs/Summary.pdf): task, method, results, Problem 2 design, limits (built by `python docs/make_summary.py`) |
| **Run it** | `pip install -r requirements.txt` then `python run.py` (outputs in `outputs/`, open `outputs/report.html`) |
| **Check it** | `python evaluate.py` (supplied data vs ground truth), `python -m pytest -q` (41 tests), `python benchmark/run_benchmark.py --quick` (about 2 min, written to `benchmark/quick/` so the committed results stay untouched) |
| **Automated** | every push runs lint, tests, the supplied-data evaluation and a short benchmark on Python 3.12 and 3.13, with the pinned versions ([.github/workflows/tests.yml](.github/workflows/tests.yml)) |
| **Supplied photos** | 64/64 part decisions correct, 5/5 missing parts found, 0 false alarms (thresholds tuned on these photos) |
| **Fresh held-out round** | synthetic: 80/80 moves, 73/80 resizes, 0 false flags in 1,600 untouched parts; photo edits: 19/22 removed parts found, 17/512 wrong under heavy degradations ([RESULTS_fresh.md](benchmark/RESULTS_fresh.md)) |
| **Confidence** | every decision carries a measured uncertainty: a part whose outline score lies within 1.5 standard errors of the threshold is marked `?` (the error grows with the blur measured in the photo, in its worst direction). Blind checks: round 4 flagged 32 of 41 wrong presence decisions ([RESULTS_r4.md](benchmark/RESULTS_r4.md)); after two fixes from it, round 5 flagged 28 of 35, with no confident error on a missing part in a degraded photo ([RESULTS_r5.md](benchmark/RESULTS_r5.md)) |
| **Known limits** | missing bolts can read as present under strong defocus, motion blur or heavy JPEG (mostly flagged `?`, not always); moved parts in real photos are not caught (0/3); nuts and bolts on the supplied photos are reported *cannot judge* for place/size because the CAD view does not match the camera closely enough |
| **What would close the gap** | a CAD render from the measured camera pose (or the 3D model), and real photos with parts missing or moved on purpose |

## Results on the supplied data

| Case / image | What was changed in the photo | Detected as absent | Correct |
|---|---|---|---|
| TestCase1 / BG_00 | nothing (reference photo) | none | yes |
| TestCase1 / BG_00_TestImage | top-right nut and washer painted out | #10 large_washer_1, #24 hex nut …1.021 | yes |
| TestCase1 / BG_00_TestImage2 | top-right nut re-pasted (pixelated, still there) | none | yes |
| TestCase1 / BG_00_TestImage3 | top-left nut scribbled over, washer kept | #25 hex nut …1.017 | yes |
| TestCase2 / BG_00 | two top bolts on the plate removed (bare holes) | #30 Bolts_M8_2, #31 Bolts_M8_1 | yes |

64 of 64 judged part decisions are correct: 5 of 5 missing parts found, no false alarms. `python evaluate.py` reproduces this against [data/ground_truth.json](data/ground_truth.json). I labelled that file by eye from the photos.

**Honest caveat:** the thresholds were chosen on these same five images, so 64/64 means "works on the supplied cases", not a measured accuracy. The [held-out benchmark](#benchmark-on-held-out-scenarios) is the measurement, and it shows where the method breaks. Four decisions sit close to a threshold and are flagged *low confidence* (`?`) in the output:

- #30 in TestCase2, absent (outline score 0.24 ± 0.07 against a threshold of 0.30),
- the scribble case #25, absent (appearance z = 3.71 against a threshold of 3.0),
- #16 M8_nuts_3 in BG_00_TestImage and BG_00_TestImage2, present (outline score 0.37 ± 0.09 and 0.43 ± 0.09). It is a small nut seen side-on inside the box, so little of its outline is visible.

The margins are not razor-thin: every decision on the five photos stays correct for an outline threshold anywhere in 0.24–0.37 (default 0.30) and an appearance threshold in 1.75–3.7 (default 3.0). `python evaluate.py` prints this sweep.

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

Python 3.12 or 3.13. `requirements.txt` pins the exact library versions that produced every result in this repository, so `python evaluate.py` and the benchmark reproduce them. The code itself only needs NumPy ≥ 1.23 and OpenCV ≥ 4.7 (it runs on Python 3.9+), but other versions can move a borderline score slightly.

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

where `settings.json` is for example `{"outline_threshold": 0.28, "appearance_z": 3.5}`. Unknown keys, and values of the wrong type (a string where a number belongs), are rejected.

Inputs are checked before any work starts. The run stops with a short `Input problem: ...` message (exit code 2) when the JSON has two parts with the same pixel value, a value of 0, or no parts; when the mask is colour-coded (several channels with different values) rather than holding the pixel value; or when none of the JSON values occur in the mask. Mask values that are missing from the JSON, and a CAD image or mask whose aspect ratio differs from the photo, are reported as warnings in the results JSON and the HTML report. So is a photo whose edges the CAD outlines do not fit after alignment (alignment score below `min_alignment_score`, 0.5; the supplied photos score 0.82–0.95): that almost always means the CAD render, mask or JSON belongs to another part or viewpoint, and every decision in that photo is then marked low confidence.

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

The fast tests cover input parsing and validation, an end-to-end synthetic scene (a plate with five nuts, one left out of the shifted, recoloured "photo"), and the place / size check on synthetic scenes with a moved part, a resized part and a wrong nut size. The slow test runs the five supplied photos against the ground truth (about 10–20 s; the whole suite takes under a minute).

Benchmark (about 9 minutes per round on 6 cores; `--fresh` runs the second round, `--quick` a short run):

```powershell
python benchmark/run_benchmark.py
```

A case folder is found automatically if it contains a CAD image, a mask, a JSON file and one or more real photos. With the task's naming, files are paired by their `<>` prefix, so one folder may hold several parts (`a_CAD.png`, `a_Mask.png`, `a_PartNamesToPixelMap.json`, `a_Real.jpeg`, `b_CAD.png`, ...) and each photo is checked only against its own CAD render, mask and JSON. With the naming of the supplied data (`FG_*` render, `Mask_*` mask, `BG_*` photos) each folder is one case. Phone photos are read upright: the EXIF orientation tag is applied. The JSON may be `{"<mask>": [{"Name", "StencilValue"}, ...]}`, a plain list of such entries, or `{"part name": value}`. The mask value may sit in a grey image or in one colour channel; in the supplied data it is the red channel.

Runtime is about 2–5 s per 12 MP photo on a laptop or CI CPU, presence and place / size check together (images are processed at 1800 px on the longest side). `{"check_placement": false}` in a `--config` file skips the latter. No GPU and no trained model are needed.

## How it works

The render and the photo look very different: dark textured metal on black versus bright zinc plating on a patterned bedsheet. Comparing colours or using feature matchers between the two is unreliable. What they share is **geometry**: where the boundaries of each part are. The method is built on that.

1. **Clean the mask.** Each part's mask gets a morphological opening and loses components smaller than about 0.005 % of the image. This strips the anti-aliasing speckle. Parts with nothing left are *not visible* in this view.

2. **Work out which outline belongs to which part.** A nut sits on a washer that sits on the box. The edge between nut and washer exists because the nut is there, so it counts as evidence for the nut, not the washer. A part is treated as lying on top of another when most of its surrounding ring lies on that other part and that part's footprint is larger. The footprint is the convex hull, so a washer that its nut hides almost completely still counts at full size. Each part keeps only the outline it draws itself.

3. **Align the CAD view to the photo** with a similarity transform (shift, scale, small rotation). The fit maximises how many outline points land on photo edges of the same orientation (oriented chamfer matching), coarse to fine. Intensity-based alignment (ECC) does not converge here because of the domain gap.

4. **Cue A, outline evidence.** For each part, search a small shift (±4 % of its size) and a small rotation. How much rotation depends on the part's shape: a small part that looks the same when turned 30° (a hex nut, a bolt head, measured from its own mask) may be turned ±30°, because real nuts sit at any angle on their bolts. Other small parts get ±10° for perspective differences, and large parts ±2°. Letting an asymmetric part turn freely would let it fit unrelated edges. Score the fraction of outline points where the photo has an edge of matching orientation that also **peaks on the outline**: it must be stronger than the edges a little to either side. That last condition rejects a bare bolt hole, whose rim sits inside the expected hexagon, and generic texture. "A little to either side" is 12 % of the part's size, and at least 4 px. In a blurred photo an edge spreads over several pixels, so the tool first measures the blur from the photo (how much its strongest edges weaken when blurred a bit more) and moves the side samples clear of it: at least 2 + 1.5 × the blur σ.

5. **Cue B, sibling appearance.** Copies of the same part type, such as the five front nuts or the five washers, look alike in the photo when they are really there. Parts are grouped by name with the trailing index stripped (`large_washer_3` → `large_washer`) and by similar visible size. For each part, a robust z-score (median and MAD, with minimum spreads so near-identical siblings do not inflate small differences) compares its colour, contrast and edge density with its siblings. This runs in two passes: first against the whole group, then against only the siblings that were not outliers in the first pass. A missing or damaged copy therefore cannot spoil the reference for the others. This catches what cue A cannot: clutter (a scribble) dense enough to fake an outline.

6. **Decide.**
   - Outline score < 0.30 → **absent**.
   - Otherwise, appearance z > 3 (and outline score < 0.70) → **absent**.
   - Otherwise → **present**.
   - Parts near a threshold, or small in the view, are marked low confidence (next section).

### How confident is each decision

An outline score is a fraction of outline points, so it is measured with a sampling error, and the tool reports it (`0.37 ± 0.09` in the HTML report, `score_se` in the JSON and CSV). Neighbouring outline points are not independent: the edge tolerance (5 px window) and the photo's blur make them agree over a stretch of `5 + 2 × blur σ` px, so only one point in that stretch counts. With `n` outline points and score `p`, the standard error is `sqrt(p(1 − p) / n_eff)` with `n_eff = n / (5 + 2σ)`. A blurred photo therefore has a wider error than a sharp one, and a small part a wider error than a large one. The blur σ used here is that of the *worst* edge direction: the same re-blur measurement, made separately for four edge orientations, so camera shake in one direction counts in full instead of being averaged with the sharp edges across it. A decision whose score lies within 1.5 standard errors of the threshold (and never closer than 0.08) is reported as low confidence, `?`. The appearance cue gets the same treatment: an appearance z within 1.0 of its limit of 3.0, on either side, is low confidence too.

This does not change any decision; it tells the operator which ones to look at. Why it matters: in a defocused or heavily compressed photo, a missing bolt (the blurred rim of its hole) and a present bolt score about the same, 0.31–0.47, so no threshold can separate them. The honest output there is "present?" rather than a confident answer. Round 4 of the benchmark was defined after this band was added and run once to measure it (see below).

## Problem 2 prototype: location and size

[part_presence/placement.py](part_presence/placement.py) implements the single-photo part of the [Problem 2 design](docs/Problem2_Architecture.md). For every small present part it:

1. **Measures** where the part's outline actually sits and how big it is, by searching its CAD outline over offset, rotation and size against the photo's oriented edges (the size sweep uses a sharp edge map, so a few percent matter).
2. **Removes shared drift.** A 2-D alignment cannot absorb the perspective of a 3-D assembly, so neighbouring parts drift together. Each part's expected position is predicted from the *other* parts (leave-one-out), leaving out its own family (a washer and its nut move together). Three drift models are tried: similarity, full affine (follows the shear of a perspective view) and local (distance-weighted median of the neighbours' shifts). Per part type, the one with the smallest leave-one-out error is used, which is cross-validation. A part's *residual* is what is judged, and for the verdict it is the smallest residual over the three models: a part that really moved is off under every model, while a corner part that one model extrapolates badly is not. A part mounted on another small part (a nut on its washer) is checked against that part instead, because they are concentric in the CAD model. If its washer is misplaced, the nut is misplaced with it. Each part's size is compared with the median size of its sibling copies, which cancels shared biases too.
3. **Estimates its own uncertainty from the photo, per part type** (and separately for parts mounted on another part): the spread of the leave-one-out residuals of its copies under the chosen model (Rayleigh 99 % radius) and of their size deviations. Because each position is predicted from the other parts, four parts cannot fit themselves perfectly and fake certainty. Washers and nuts are judged separately because they measure very differently: a flat washer ring fits sharply, while a nut with a bolt tip and an arbitrary turn does not.
4. **Decides:** `OK`, `MISPLACED` (residual above 15 % of the part's size), `WRONG_SIZE` (outside ±8 % of its siblings, at least 2 px on the radius, and fitting clearly better there than anywhere within tolerance), or `CANNOT_JUDGE` when its type has fewer than three measured copies or an uncertainty above the tolerance. Size is judged only for types whose location can be judged. A part not found at its CAD position is looked for up to 1.2 part sizes away and, if found there, reported present but `MISPLACED` instead of missing.

**On the supplied photos it judges what it can measure and says CANNOT_JUDGE for the rest.**

| Photo | Washers (5 copies) | Hex nuts, on their washer | Hex nuts, free-standing | Others |
|---|---|---|---|---|
| TestCase1 / BG_00 | located to ±9 %: all 5 OK | ±40 %: cannot judge | ±32 %: cannot judge | single copies: cannot judge |
| TestCase1 / BG_00_TestImage | ±15 % (4 left): all 4 OK | ±44 %: cannot judge | ±53 %: cannot judge | cannot judge |
| TestCase1 / BG_00_TestImage2 | ±15.4 %: cannot judge | ±54 %: cannot judge | ±60 %: cannot judge | cannot judge |
| TestCase1 / BG_00_TestImage3 | ±12 %: all 5 OK | ±34 %: cannot judge | ±38 %: cannot judge | cannot judge |
| TestCase2 / BG_00 | – | – | – | 2 copies per bolt type: cannot judge |

The tolerance is 15 % of the part's size. Washer sizes agree to ±2 % (±11 % in BG_00_TestImage). Nuts scatter much more, even against the washer they sit on: the CAD renders were not made from the photos' exact camera pose, the real nuts show bolt tips that the CAD view lacks, and parts that stand proud of the plate shift with viewpoint. Reporting OK or MISPLACED for the nuts would be guessing. This is the measured argument for the camera pose and re-render step in the design.

**Where the CAD view matches the camera, it works.** On 20 synthetic scenes per edit type with random seeds never used while building it (seeds 300–319), it flags 80 of 80 moved parts, 73 of 80 resized parts and 14 of 20 nuts of the wrong size, with no false flag on 1,600 unchanged part checks. The median measurement error is 1–1.6 px for offsets and 2.5–3.7 % for sizes. Details in the [benchmark](#benchmark-on-held-out-scenarios).

![placement example](benchmark/examples/synthetic__seed100__move_large.jpg)

## Benchmark on held-out scenarios

[benchmark/](benchmark/) builds scenarios that did not exist while the presence thresholds were chosen, runs the full pipeline on each, and scores every part. It has been run in five rounds, and all results are kept. Rounds 2 and 3 were regenerated after the confidence band was added; their decisions are identical to before (the band only adds flags), and they now also count confident errors. Rounds 2–4 were produced before the round-4 fixes, which again change only flags.

| Round | File | What it is |
|---|---|---|
| 1 | [RESULTS_round1.md](benchmark/RESULTS_round1.md) | The first, blind run of 239 scenarios (synthetic seeds 100–119, edits and nine degradations of the supplied photos). Unchanged. |
| 2 | [RESULTS.md](benchmark/RESULTS.md) | The same scenarios after the fixes below. **Not blind:** the fixes were made after studying round 1 and the development seeds 3, 5, 7. |
| 3 | [RESULTS_fresh.md](benchmark/RESULTS_fresh.md) | The check of those fixes: new synthetic seeds 300–319 (never run before), eight other photo degradations (other blur kinds and strengths, stronger noise and JPEG, other lighting, another rotation), other edit sizes. Its photo part was run once on an intermediate version; nothing was tuned on it. No setting was changed after this run. |
| 4 | [RESULTS_r4.md](benchmark/RESULTS_r4.md) | The check of the confidence band: new synthetic seeds 400–419, eight degradations no earlier round used (stronger defocus, horizontal motion blur, JPEG q10, down- and up-sampling, noise on a blurred photo, vignetting, a shadow band, a 2° rotation), other edit sizes. Run once and kept unchanged. |
| 5 | [RESULTS_r5.md](benchmark/RESULTS_r5.md) | The check of two fixes made after round 4 (worst-direction blur, appearance band): seeds 500–519, eight more unused degradations (another defocus size, vertical and diagonal motion blur, blur plus JPEG q20, down- and up-sampling to a third, noise σ = 25, contrast 0.4, rotation with scaling), other edit sizes. Run once; no setting was changed after it. |

**Fixes made after round 1** (each is a general correction, explained in [How it works](#how-it-works) and [Problem 2 prototype](#problem-2-prototype-location-and-size)):

1. **Occlusion order.** A washer that its nut hides almost completely shows less visible area than the nut, so the nut was never treated as sitting on it, and the washer claimed the nut's edge as its own evidence. That is why inpainted washers stayed "present". Footprints are now compared by convex hull.
2. **Blur.** The ridge test's side samples are moved clear of a blurred edge, scaled by the blur measured from the photo. Sharp photos are unaffected (the floor stays 4 px).
3. **Place / size uncertainty.** Residuals are now leave-one-out, per part type, with the drift model chosen by cross-validation, and nuts are checked against their washer. Pooled in-sample residuals had let four TestCase2 bolts fit themselves and "find" the two missing ones.

Round 1 → round 3, the blind check:

| Scenarios | Round 1 (blind) | Round 3 (blind check of the fixes) |
|---|---|---|
| Synthetic, nothing changed: false flags | 0/260 | 0/260 |
| Synthetic, removed parts flagged | 40/40 | 40/40 |
| Synthetic, moved parts (0.3 and 0.6 × size) flagged | 78/80 | 80/80 |
| Synthetic, resized washer + nut flagged | 75/80 | 73/80 |
| Synthetic, wrong nut size flagged | 17/20 | 14/20 |
| Synthetic, false place / size flags on unchanged parts | 0/1,340 | 0/1,340 |
| Supplied photos, removed part (with what sits on it) flagged | 10/17 | 19/22 |
| Supplied photos, global degradations: wrong presence decisions | 17/576 (3 %) | 17/512 (3 %), on harder degradations; round 2 on round 1's degradations: 5/576 (1 %) |
| Supplied photos, moved part flagged | 0/3 | 0/3 |
| Supplied photos, resized part flagged | 8/34 | 11/34 |
| Supplied photos, false place / size flags on unchanged parts | 6/1,194 | 4/985 |

*Flagged* = reported absent, misplaced or wrong size, so an operator would look at it. Every single miss and false alarm is listed in the results files.

What this says:

- **The method is sound when the CAD view matches the camera.** Every removal and every move is found, sizes and offsets are measured to about a pixel, and nothing unchanged is flagged.
- **On the real photos, presence is strong and place / size is partial.** Removed parts are found 19 of 22 times; the misses are the side-on nut #27 and the two side bolts of TestCase2 (#15, #19), which show little outline in any case. Washers are located and sized there, nuts and bolts are not (see the table above), so moved or resized nuts are reported "cannot judge" instead of being caught. Moved parts on the real photos are missed (0/3): all three are side-on fasteners whose type cannot be judged.
- **Remaining robustness gaps on degraded photos** (round 3, 17 wrong presence decisions out of 512): 10 are present parts reported absent, half of them the small side-on nut #16 under blur or strong noise (σ = 20). 7 are missing parts reported present: the scribbled nut #25 under blur, and the two missing TestCase2 bolts under defocus, motion blur or JPEG quality 15, where the blurred rim of the bare hole reaches the bolt outline. The last group does not come from the blur adaptation: the bolts score the same with it switched off.
- **TestCase2 removals:** when bolt #15 is painted out, the missing bolts #30/#31 score just above the threshold and are reported present; their type then has four measured copies, so their size is judged as wrong. They are still flagged for an operator, but with the wrong verdict.
- **The hand-edited washer #10 in BG_00_TestImage2** is called "88 % size" in 4 of the 17 degraded versions of that photo, where the washers happen to become judgeable. A difference image shows that the hand edit cut out and re-pasted that washer and its nut, but its true pasted size could not be measured, so the benchmark counts these as false alarms.

**Confidence (round 4, blind).** Of 2,647 presence decisions, 41 were wrong and 32 of those carried `?`. On the degraded photos 27 of the 33 wrong decisions were flagged. The 9 confident errors:
- the side-on nut #16 lost under horizontal motion blur or noise on a blurred photo (2);
- nut #24 lost under noise on a blurred photo (1);
- the scribbled nut #25 read as present under motion blur or a shadow band (2). That decision rests on the appearance cue, which the band does not cover;
- missing bolt #31 read as present under horizontal motion blur (1). The blur estimate is isotropic, so it underrates one-directional blur;
- in the removal scenarios, the side bolts #15 and #19 read as present after being painted out, and #31 read as present when #15 was painted out (3).

The cost of the flag: on the real photos, 21 % of correct decisions in the degraded versions and 6–8 % in the others carry `?`. On the synthetic scenes about half do, because their nuts are small (under 2,500 px), and small parts are always marked low confidence. Rounds 2 and 3: in round 3, 21 of 25 wrong decisions carry `?` (16 of the 17 on degraded photos); in round 2, 10 of 16. Round 3 is not a blind test of the band, though: its degraded TestCase2 photos are where I studied the problem before choosing the formula. Round 4 is the blind measurement.

**Two fixes from round 4, checked blind in round 5.** Round 4 showed that horizontal camera shake hid in the overall blur estimate (0.8 px measured for about 5 px of shake) and that appearance decisions had no band. The band now uses the worst-direction blur, and appearance z within 1.0 of its limit is flagged. Round 5, on new seeds and degradations: of 2,647 presence decisions, 35 were wrong and 28 of those carried `?` (22 of 26 on degraded photos). None of the 7 confident errors is a missing part read as present in a degraded photo. They are:
- the side-on nut #16 lost under strong noise (2), and nut #32 lost under diagonal motion blur (1);
- the scribbled nut #25 read as present at contrast 0.4 (1);
- the three removal cases already seen in round 4: painted-out side bolts #15 and #19, and #31 next to the painted-out #15.

The cost of the flag on the real photos: 27 % of correct decisions in the degraded versions and 7–10 % in the others carry `?`.

The first things to add are a pose-corrected CAD render (Problem 2, step 1), which would make nuts and bolts judgeable on real photos, and labelled photos of really missing parts instead of inpainted ones.

## Limitations

- **One viewpoint.** Parts hidden in the CAD view cannot be judged. A second camera angle would cover them.
- **Assumes the CAD render was made from roughly the photo's viewpoint**, as in the supplied data. The alignment corrects a few percent of shift and scale and about 2° of rotation, not an arbitrary view.
- **The sibling cue needs at least three copies of a part type** (two clean peers in the second pass). A unique part relies on outline evidence alone.
- **Thresholds were tuned on the five supplied images.** The held-out benchmark confirms them on synthetic scenes and edited photos, but more labelled photos with really missing parts are the first thing to add.
- **Heavy blur, defocus or strong noise** can still make a small side-on nut lose its outline (reported absent), or let the blurred rim of a bare bolt hole pass as the bolt (reported present). Most such decisions are flagged `?` (28 of 35 wrong decisions in the blind round 5), but not all: a small nut lost under strong noise or diagonal shake can still be reported absent with high confidence.
- **A part replaced by a similar-looking wrong part** (for example a smaller nut) passes the presence check. The place / size prototype catches it only for part types whose size the photo supports: on the supplied photos the washers, not the nuts.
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
docs/                      Problem 2 architecture (markdown + diagram), one-page Summary.pdf and its build script
```
