# CAD vs real image: part presence check

Given a photo of a physical assembly, a render of its CAD model from the same viewpoint, a label mask of the CAD parts and a JSON mapping part names to mask values, this tool reports for **every part in the JSON** whether it is **present** or **absent** in the photo. It then draws the result on both images.

- **Problem 1 (working code):** this repository.
- **Problem 2 (architecture for location and dimension checks):** [docs/Problem2_Architecture.md](docs/Problem2_Architecture.md)

## Results on the supplied data

| Case / image | What was changed in the photo | Detected as absent | Correct |
|---|---|---|---|
| TestCase1 / BG_00 | nothing (reference photo) | none | yes |
| TestCase1 / BG_00_TestImage | top-right nut and washer painted out | #10 large_washer_1, #24 hex nut …1.021 | yes |
| TestCase1 / BG_00_TestImage2 | top-right nut re-pasted (pixelated, still there) | none | yes |
| TestCase1 / BG_00_TestImage3 | top-left nut scribbled over, washer kept | #25 hex nut …1.017 | yes |
| TestCase2 / BG_00 | two top bolts on the plate removed (bare holes) | #30 Bolts_M8_2, #31 Bolts_M8_1 | yes |

64 of 64 judged part decisions are correct: 5 of 5 missing parts found, no false alarms. `python evaluate.py` reproduces this against [data/ground_truth.json](data/ground_truth.json). I labelled that file by eye from the photos.

**Honest caveat:** the thresholds were chosen on these same five images. There is no separate test set, so treat the numbers as "works on the supplied cases", not as a measured accuracy. Three parts sit close to a threshold and are flagged *low confidence* (`?`) in the output:

- #30 in TestCase2, absent (outline score 0.24 against a threshold of 0.30),
- the scribble case #25, absent (appearance z = 3.75 against a threshold of 3.0),
- #16 M8_nuts_3 in two TestCase1 photos, present (outline score 0.36–0.37). It is a small nut seen side-on inside the box, so little of its outline is visible.

Some parts are reported **not visible**: 18 of 32 in TestCase1, 24 of 32 in TestCase2. In the CAD mask these parts are hidden behind other parts. All that's left of them is scattered 1-pixel speckle that the renderer leaks through. No single photo from this viewpoint can confirm or deny them, so the tool says so instead of guessing.

## Output

For each real image, `outputs/<case>/` contains:

| File | Shows |
|---|---|
| `<image>_cad_annotated.jpg` | **1.** parts on the CAD image: green outline = present in the photo, red dashed outline with hatching = absent |
| `<image>_real_annotated.jpg` | **1.** the same on the real photo |
| `<image>_absent_only.jpg` | **2.** only the absent parts, highlighted on the photo |
| `<image>_panel.jpg` | CAD and photo side by side, with the status of every part in the JSON |
| `<image>_results.json` | per part: status, confidence, reason, scores, location in the photo |

`outputs/summary.csv` lists every decision. `outputs/report.html` puts everything on one page, missing parts first.

How to read the images:

- Both views are cropped to the assembly and use the same colours.
- Absent parts differ from present ones by **pattern as well as colour** (dashed outline, hatched fill), so the result survives greyscale printing and red-green colour blindness. Tag colours meet WCAG AA contrast for white text.
- Each tag gives the part's pixel value from the JSON (`#24`); absent parts also carry the name, shortened in the middle so the distinguishing suffix stays visible. A thin leader line joins a tag that had to move away from its part.
- `?` after a tag means low confidence.
- The panel lists judged parts (absent first), then one line naming the parts that are hidden in this CAD view.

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

The fast tests cover input parsing and validation, plus an end-to-end synthetic scene (a plate with five nuts, one left out of the shifted, recoloured "photo"). The slow test runs the five supplied photos against the ground truth (about 45 s).

A case folder is found automatically if it contains a CAD image (`*_CAD.*` or `FG_*`), a mask (`*Mask*`), a JSON file, and one or more real photos (`*_Real.*` or `BG_*`). The JSON may be `{"<mask>": [{"Name", "StencilValue"}, ...]}`, a plain list of such entries, or `{"part name": value}`. The mask value may sit in a grey image or in one colour channel; in the supplied data it is the red channel.

Runtime is about 8–10 s per 12 MP photo on a laptop CPU (images are processed at 1800 px on the longest side). No GPU and no trained model are needed.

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

## Limitations

- **One viewpoint.** Parts hidden in the CAD view cannot be judged. A second camera angle would cover them.
- **Assumes the CAD render was made from roughly the photo's viewpoint**, as in the supplied data. The alignment corrects a few percent of shift and scale and about 2° of rotation, not an arbitrary view.
- **The sibling cue needs at least three copies of a part type** (two clean peers in the second pass). A unique part relies on outline evidence alone.
- **Thresholds were tuned on the five supplied images.** More labelled photos, especially real missing parts rather than edited ones, are the first thing to add.
- **A part replaced by a similar-looking wrong part** (for example a smaller nut) would pass as present. That is a dimension question, covered in the Problem 2 design.

## Layout

```
run.py                     command-line entry point
evaluate.py                compares outputs with data/ground_truth.json
part_presence/
  io_utils.py              loading images / masks / part JSON, case discovery
  masks.py                 mask cleaning, outlines, normals, occlusion order
  edges.py                 colour gradients and orientation-binned edge maps
  registration.py          CAD-to-photo alignment (oriented chamfer)
  detector.py              outline evidence, decision logic, result types
  appearance.py            sibling appearance consistency
  visualize.py             annotated images and panels
  report.py                JSON / CSV / HTML output
tests/                     input validation, synthetic end-to-end, regression on data/
data/                      supplied test cases + ground_truth.json
outputs/                   generated results
docs/                      Problem 2 architecture (markdown + diagram)
```
