"""Benchmark on scenarios that were not used while the method was developed.

    python benchmark/run_benchmark.py              # main round, about 25 minutes on 6 cores
    python benchmark/run_benchmark.py --fresh      # fresh round: new seeds, degradations and edit sizes
    python benchmark/run_benchmark.py --round r4   # round 4: blind check of the confidence band
    python benchmark/run_benchmark.py --round r5   # round 5: blind check of the round-4 follow-ups
    python benchmark/run_benchmark.py --quick      # a few scenarios per family, written to benchmark/quick/

The main round writes benchmark/RESULTS.md, results.json and examples/; the
fresh round RESULTS_fresh.md, results_fresh.json and examples_fresh/; round 4
RESULTS_r4.md, results_r4.json and examples_r4/.
Generated inputs go to benchmark/_work*/ (not committed). See scenes.py for
how the scenarios are made.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import scenes  # noqa: E402
from part_presence.detector import ABSENT, NOT_VISIBLE, PRESENT, PresenceDetector  # noqa: E402
from part_presence.io_utils import discover_cases, imwrite  # noqa: E402

FLAGS = ("MISPLACED", "WRONG_SIZE")

ROUNDS = {
    # seeds below 100 were used while developing the placement check; the benchmark never uses them
    "main": {"seed0": 100, "perturb": scenes.PERTURBATIONS, "move": 0.6, "resize": (0.80, 1.25),
             "md": "RESULTS.md", "json": "results.json", "examples": "examples", "work": "_work",
             "title": "Benchmark, main round",
             "intro": "These scenarios were first run blind, before any setting had seen them: that result is "
                      "kept unchanged in [RESULTS_round1.md](RESULTS_round1.md). The fixes described in the "
                      "README were made after studying it (and the development seeds 3, 5, 7), so this rerun "
                      "of the same scenarios is no longer blind. [RESULTS_fresh.md](RESULTS_fresh.md) is the "
                      "check on scenarios the fixes were not developed on. "
                      "The confidence band added later (round 4) changes only which decisions carry the "
                      "low-confidence flag, never a decision itself."},
    # defined after the round-1 fixes; nothing was tuned on it
    "fresh": {"seed0": 300, "perturb": scenes.PERTURBATIONS_FRESH, "move": 0.45, "resize": (0.85, 1.20),
              "md": "RESULTS_fresh.md", "json": "results_fresh.json", "examples": "examples_fresh",
              "work": "_work_fresh", "title": "Benchmark, fresh round (blind check of the fixes)",
              "intro": "New synthetic seeds (300 onwards, never run before), new photo degradations (other "
                       "blur kinds and strengths, stronger noise and JPEG, other lighting, another rotation) and "
                       "other edit sizes (moves of 0.45 x part size, resizes to 85 % / 120 %). The photo part was "
                       "run once before, on an intermediate version (with seeds 200 onwards); its totals were "
                       "seen but nothing was tuned on it. No setting was changed after this run. "
                       "The confidence band added later (round 4) changes only which decisions carry the "
                       "low-confidence flag, never a decision itself."},
    # defined after the confidence band (detector step 7) was added; run once, nothing changed after it
    "r4": {"seed0": 400, "perturb": scenes.PERTURBATIONS_R4, "move": 0.5, "resize": (0.82, 1.22),
           "md": "RESULTS_r4.md", "json": "results_r4.json", "examples": "examples_r4",
           "work": "_work_r4", "title": "Benchmark, round 4 (blind check of the confidence band)",
           "intro": "Defined after the confidence band was added (README, *How confident is each decision*): "
                    "new synthetic seeds (400 onwards), photo degradations none of the earlier rounds used "
                    "(stronger defocus, horizontal motion blur, JPEG q10, down- and up-sampling, noise on a "
                    "blurred photo, vignetting, a shadow band, a 2 deg rotation) and other edit sizes (moves of "
                    "0.5 x part size, resizes to 82 % / 122 %). It was run once; no setting was changed after "
                    "it. Its point is the *confident* column: how many wrong presence decisions the tool "
                    "reported without a low-confidence flag."},
    # defined after the round-4 follow-ups (worst-direction blur, appearance band); run once
    "r5": {"seed0": 500, "perturb": scenes.PERTURBATIONS_R5, "move": 0.4, "resize": (0.84, 1.18),
           "md": "RESULTS_r5.md", "json": "results_r5.json", "examples": "examples_r5",
           "work": "_work_r5", "title": "Benchmark, round 5 (blind check of the round-4 follow-ups)",
           "intro": "Defined after two follow-ups to round 4: the confidence band now uses the blur of the "
                    "worst edge direction (so camera shake widens it) and the appearance cue has a band of its "
                    "own. New synthetic seeds (500 onwards), photo degradations no earlier round used (defocus "
                    "of another size, vertical and diagonal motion blur, blur plus JPEG q20, down- and "
                    "up-sampling to a third, noise sigma 25, contrast 0.4, rotation with scaling) and other edit "
                    "sizes (moves of 0.4 x part size, resizes to 84 % / 118 %). Run once; no setting was changed "
                    "after it."},
}


# ----------------------------------------------------------------------------- building scenarios
def photo_scenarios(data_root: str, gt: dict, quick: bool, rnd: dict, work: str) -> list:
    out = []
    cases = {c.name: c for c in discover_cases(data_root)}
    # global degradations of every supplied photo
    for case in cases.values():
        for real in case.real_paths:
            key = f"{case.name}/{os.path.basename(real)}"
            if key not in gt:
                continue
            img = cv2.imdecode(np.fromfile(real, np.uint8), cv2.IMREAD_COLOR)
            kinds = rnd["perturb"][:3] if quick else rnd["perturb"]
            for kind in kinds:
                sid = f"photo_degrade__{case.name}_{os.path.splitext(os.path.basename(real))[0]}__{kind}"
                path = os.path.join(work, sid + ".png")
                imwrite(path, scenes.perturb(img, kind))
                out.append({"id": sid, "family": "photo_degrade", "kind": kind,
                            "paths": {"real": path, "cad": case.cad_path, "mask": case.mask_path, "json": case.json_path},
                            "base_absent": sorted(gt[key]), "modified": [], "expect_absent": sorted(gt[key])})
    # local edits on the two reference photos
    for cname in ("TestCase1", "TestCase2"):
        case = cases[cname]
        real = [r for r in case.real_paths if os.path.basename(r) == "BG_00.png"][0]
        base = set(gt[f"{cname}/BG_00.png"])
        res, ctx = PresenceDetector().detect(real, case.cad_path, case.mask_path, case.json_path)
        status = {p.value: p.status for p in res.parts}
        maxdim = max(ctx.work_size)
        small = [v for v, g in ctx.geoms.items() if g.visible and status.get(v) == PRESENT
                 and g.diameter < 0.08 * maxdim]
        large = {v for v, g in ctx.geoms.items() if g.visible and g.diameter >= 0.08 * maxdim}
        if quick:
            small = small[:3]
        img = ctx.real
        paths = {"cad": case.cad_path, "mask": case.mask_path, "json": case.json_path}
        for v in small:
            unit = [v] + [c for c in scenes.descendants(ctx.geoms, v) if status.get(c) == PRESENT]
            um = scenes.unit_mask(ctx, unit)
            D = scenes.unit_diameter_full(ctx, v)
            tag = f"{cname}_part{v}"
            edits = [("photo_remove", "remove", scenes.inpaint(img, um, D), {})]
            top = set(ctx.geoms[v].parents) <= large
            if top:
                d = scenes.free_direction(ctx, unit, rnd["move"] * ctx.geoms[v].diameter)
                if d is not None:
                    dx, dy = d[0] / ctx.scale, d[1] / ctx.scale
                    M = np.float32([[1, 0, dx], [0, 1, dy]])
                    edits.append(("photo_move", "move", scenes.paste(scenes.inpaint(img, um, D), img, um, M, D),
                                  {"offset_px": [round(dx, 1), round(dy, 1)]}))
                cy, cx = [float(np.mean(a)) for a in np.nonzero(um)]
                for f in rnd["resize"]:
                    M = cv2.getRotationMatrix2D((cx, cy), 0.0, f)
                    bg = scenes.inpaint(img, um, D) if f < 1 else img
                    edits.append(("photo_resize", f"resize_{f:.2f}", scenes.paste(bg, img, um, M, D),
                                  {"size_ratio": f}))
            for fam, kind, edited, applied in edits:
                sid = f"{fam}__{tag}__{kind}"
                path = os.path.join(work, sid + ".png")
                imwrite(path, edited)
                out.append({"id": sid, "family": fam, "kind": kind, "paths": {"real": path, **paths},
                            "base_absent": sorted(base), "modified": sorted(unit),
                            "expect_absent": sorted(base | set(unit)) if fam == "photo_remove" else sorted(base),
                            "applied": applied})
    return out


SYN_KINDS = ["none", "remove", "move_small", "move_large", "resize_0.80", "resize_1.20", "nut_0.80"]


def synthetic_scenarios(n_seeds: int, seed0: int, work: str) -> list:
    out = []
    for seed in range(seed0, seed0 + n_seeds):
        for kind in SYN_KINDS:
            sid = f"synthetic__seed{seed:03d}__{kind}"
            info = scenes.synthetic_scene(os.path.join(work, sid), seed, kind)
            out.append({"id": sid, "family": "synthetic_" + kind.split("_")[0] if not kind.startswith("move")
                        else "synthetic_" + kind, "kind": kind, "paths": info["paths"], "base_absent": [],
                        "modified": info["modified"], "expect_absent": info["expect_absent"],
                        "expect_placement": info["expect_placement"], "applied": info["applied"]})
    return out


# ----------------------------------------------------------------------------- running
def run_one(scn: dict) -> dict:
    cv2.setNumThreads(1)
    p = scn["paths"]
    t = time.time()
    res, ctx = PresenceDetector().detect(p["real"], p["cad"], p["mask"], p["json"])
    if scn.get("example"):
        from part_presence.visualize import make_outputs
        imgs = make_outputs(ctx, res, scn["id"].replace("__", " / "))
        imwrite(os.path.join(scn["example_dir"], scn["id"] + ".jpg"), imgs["panel"], quality=85)
    parts = {str(q.value): {"name": q.name, "status": q.status, "confidence": q.confidence,
                            "placement": q.placement,
                            "offset_px": q.offset_px, "offset_rel": q.offset_rel, "size_ratio": q.size_ratio}
             for q in res.parts}
    return {"id": scn["id"], "seconds": round(time.time() - t, 1), "parts": parts,
            "placement": res.registration.get("placement")}


# ----------------------------------------------------------------------------- scoring
def score(scn: dict, out: dict) -> dict:
    parts = out["parts"]
    fam = scn["family"]
    modified = set(scn["modified"])
    exp_absent = set(scn["expect_absent"])
    exp_place = {int(k): v for k, v in scn.get("expect_placement", {}).items()}
    r = {"mod_n": 0, "mod_flagged": 0, "mod_exact": 0, "unmod_n": 0, "unmod_presence_wrong": 0,
         "unmod_false_flag": 0, "unmod_cannot_judge": 0, "presence_n": 0, "presence_wrong": 0,
         "presence_wrong_confident": 0, "presence_right_lowconf": 0, "errors": [], "measure": []}
    for k, q in parts.items():
        v = int(k)
        if q["status"] == NOT_VISIBLE:
            continue
        flagged = q["status"] == ABSENT or q["placement"] in FLAGS
        conf = q.get("confidence", "high")
        cnote = " (low confidence)" if conf == "low" else ""
        # presence decisions: unedited parts, and edited parts that were removed
        if v not in modified or v in exp_absent:
            p_wrong = (q["status"] == ABSENT) != (v in exp_absent)
            r["presence_n"] += 1
            r["presence_wrong"] += p_wrong
            r["presence_wrong_confident"] += p_wrong and conf != "low"
            r["presence_right_lowconf"] += (not p_wrong) and conf == "low"
        if v in modified:
            r["mod_n"] += 1
            r["mod_flagged"] += flagged
            if v in exp_absent:
                exact = q["status"] == ABSENT
            elif v in exp_place:
                exact = q["status"] == PRESENT and q["placement"] == exp_place[v]
            elif fam == "photo_move":
                exact = q["placement"] == "MISPLACED"
            elif fam == "photo_resize":
                exact = q["placement"] == "WRONG_SIZE"
            else:
                exact = not flagged
            r["mod_exact"] += exact
            if not flagged:
                r["errors"].append(f"#{v} {q['name']}: modified, reported {q['status']}/{q['placement']}{cnote}")
            if exact and q["placement"] == "MISPLACED" and "offset_cad_px" in scn.get("applied", {}):
                a = np.hypot(*scn["applied"]["offset_cad_px"])
                r["measure"].append(("offset", abs(np.hypot(*q["offset_px"]) - a), a))
            if exact and q["placement"] == "WRONG_SIZE" and "size_ratio" in scn.get("applied", {}):
                r["measure"].append(("size", abs(q["size_ratio"] - scn["applied"]["size_ratio"]), None))
        else:
            r["unmod_n"] += 1
            wrong = (q["status"] == ABSENT) != (v in exp_absent)
            r["unmod_presence_wrong"] += wrong
            r["unmod_false_flag"] += q["placement"] in FLAGS
            r["unmod_cannot_judge"] += q["placement"] == "CANNOT_JUDGE"
            if wrong or q["placement"] in FLAGS:
                r["errors"].append(f"#{v} {q['name']}: unmodified, reported {q['status']}/{q['placement']}{cnote}")
    return r


def family_text(rnd: dict) -> dict:
    a, b = rnd["resize"]
    return {
    "photo_degrade": ("Supplied photos, global degradation (" + ", ".join(rnd["perturb"]) + ")", "-"),
    "photo_remove": ("Supplied photos, part (with what sits on it) removed (inpainted)", "ABSENT"),
    "photo_move": (f"Supplied photos, part moved {rnd['move']} x its size", "ABSENT or MISPLACED"),
    "photo_resize": (f"Supplied photos, part resized to {100 * a:.0f} % / {100 * b:.0f} %", "ABSENT or WRONG_SIZE"),
    "synthetic_none": ("Synthetic, nothing changed", "-"),
    "synthetic_remove": ("Synthetic, washer + nut removed", "ABSENT"),
    "synthetic_move_small": ("Synthetic, washer + nut moved 0.3 x washer size", "PRESENT + MISPLACED"),
    "synthetic_move_large": ("Synthetic, washer + nut moved 0.6 x washer size", "PRESENT + MISPLACED"),
    "synthetic_resize": ("Synthetic, washer + nut scaled to 80 % / 120 %", "PRESENT + WRONG_SIZE"),
    "synthetic_nut": ("Synthetic, nut alone scaled to 80 % (wrong nut size)", "PRESENT + WRONG_SIZE"),
    }


def write_report(scns, outs, path_md, path_json, wall, rnd):
    FAMILY_TEXT = family_text(rnd)
    by_id = {o["id"]: o for o in outs}
    fams = {}
    rows = []
    for scn in scns:
        out = by_id[scn["id"]]
        r = score(scn, out)
        f = fams.setdefault(scn["family"], {"n": 0, "mod_n": 0, "mod_flagged": 0, "mod_exact": 0, "unmod_n": 0,
                                            "unmod_presence_wrong": 0, "unmod_false_flag": 0,
                                            "unmod_cannot_judge": 0, "presence_n": 0, "presence_wrong": 0,
                                            "presence_wrong_confident": 0, "presence_right_lowconf": 0,
                                            "measure": [], "errors": [], "sec": []})
        f["n"] += 1
        f["sec"].append(out["seconds"])
        for k in ("mod_n", "mod_flagged", "mod_exact", "unmod_n", "unmod_presence_wrong", "unmod_false_flag",
                  "unmod_cannot_judge", "presence_n", "presence_wrong", "presence_wrong_confident",
                  "presence_right_lowconf"):
            f[k] += r[k]
        f["measure"] += r["measure"]
        f["errors"] += [f"{scn['id']}: {e}" for e in r["errors"]]
        rows.append({"id": scn["id"], "family": scn["family"], **{k: v for k, v in r.items() if k != "measure"},
                     "placement_model": out.get("placement")})

    def pct(a, b):
        return "-" if b == 0 else f"{a}/{b} ({100.0 * a / b:.0f} %)"

    name = next(k for k, v in ROUNDS.items() if v["md"] == os.path.basename(path_md))
    cmd = "python benchmark/run_benchmark.py" + {"main": "", "fresh": " --fresh"}.get(name, f" --round {name}")
    lines = [f"# {rnd['title']}", "",
             f"Generated by `{cmd}` (see `benchmark/scenes.py`). None of these scenarios existed while the "
             f"presence thresholds were chosen. {rnd['intro']}", "",
             f"{len(scns)} scenarios, {sum(f['mod_n'] for f in fams.values())} edited parts, "
             f"{sum(f['unmod_n'] for f in fams.values())} unedited part checks; wall time {wall / 60:.1f} min.", "",
             "| Scenario family | Runs | Expected for edited parts | Edited parts flagged | Exact verdict | "
             "Unedited parts: wrong presence | Unedited parts: false placement flag | "
             "Wrong presence decisions: reported with high confidence | Measurement error (median) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for fam in FAMILY_TEXT:
        if fam not in fams:
            continue
        f = fams[fam]
        text, expect = FAMILY_TEXT[fam]
        offs = [m[1] for m in f["measure"] if m[0] == "offset"]
        sizes = [m[1] for m in f["measure"] if m[0] == "size"]
        meas = []
        if offs:
            meas.append(f"offset {np.median(offs):.1f} px")
        if sizes:
            meas.append(f"size {np.median(sizes):.3f}")
        lines.append(f"| {text} | {f['n']} | {expect} | {pct(f['mod_flagged'], f['mod_n'])} | "
                     f"{pct(f['mod_exact'], f['mod_n'])} | {pct(f['unmod_presence_wrong'], f['unmod_n'])} | "
                     f"{pct(f['unmod_false_flag'], f['unmod_n'])} | "
                     f"{f['presence_wrong_confident']} of {f['presence_wrong']} | {', '.join(meas) or '-'} |")
    tw = sum(f["presence_wrong"] for f in fams.values())
    twc = sum(f["presence_wrong_confident"] for f in fams.values())
    tn = sum(f["presence_n"] for f in fams.values())
    tl = sum(f["presence_right_lowconf"] for f in fams.values())
    lines += ["", "*Flagged* = reported ABSENT, MISPLACED or WRONG_SIZE, i.e. an operator would look at it. "
              "*Exact* = the specific verdict in the third column. On the supplied photos the place / size check "
              "can judge only part types that it measures precisely there (the washers, in some photos; see "
              "README); other moved or resized parts can only be caught as ABSENT at their CAD position.", "",
              f"**Confidence.** Of {tn} presence decisions (unedited parts and removed parts), {tw} were wrong; "
              f"{twc} of those were reported with high confidence, the other {tw - twc} carried the "
              f"low-confidence flag (`?`) that tells an operator to look. The flag's cost: {tl} correct "
              f"decisions ({100.0 * tl / max(tn, 1):.1f} %) were also flagged.", ""]
    lines += ["## Every miss and false alarm", ""]
    any_err = False
    for fam in FAMILY_TEXT:
        if fam in fams and fams[fam]["errors"]:
            any_err = True
            lines.append(f"**{FAMILY_TEXT[fam][0]}**")
            lines.append("")
            lines += [f"- {e}" for e in fams[fam]["errors"]]
            lines.append("")
    if not any_err:
        lines.append("None.")
    lines += ["", "## Example outputs", ""]
    for scn in scns:
        if scn.get("example"):
            ex = os.path.basename(rnd["examples"])   # relative to the report's own folder
            lines.append(f"- `{scn['id']}`: [{ex}/{scn['id']}.jpg]({ex}/{scn['id']}.jpg)")
    with open(path_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(path_json, "w", encoding="utf-8") as fh:
        json.dump({"families": {k: {kk: vv for kk, vv in v.items() if kk not in ("measure", "sec")}
                                for k, v in fams.items()}, "scenarios": rows}, fh, indent=1, default=float)
    return fams


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="run the fresh round instead of the main round")
    ap.add_argument("--round", choices=sorted(ROUNDS), default=None, help="which round to run")
    a = ap.parse_args()
    rnd = ROUNDS[a.round or ("fresh" if a.fresh else "main")]
    if a.quick:   # a smoke run: never overwrite the committed results of a full round
        rnd = dict(rnd, **{k: "quick/" + rnd[k] for k in ("md", "json", "examples", "work")})
        os.makedirs(os.path.join(HERE, "quick"), exist_ok=True)
    work, examples = os.path.join(HERE, rnd["work"]), os.path.join(HERE, rnd["examples"])
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    shutil.rmtree(examples, ignore_errors=True)
    os.makedirs(examples)
    with open(os.path.join(a.data, "ground_truth.json"), encoding="utf-8") as fh:
        gt = {k: set(v) for k, v in json.load(fh).items() if not k.startswith("_")}

    t0 = time.time()
    print("building scenarios ...", flush=True)
    scns = (photo_scenarios(a.data, gt, a.quick, rnd, work)
            + synthetic_scenarios(2 if a.quick else a.seeds, rnd["seed0"], work))
    seen = set()
    for s in scns:   # one example image per family
        if s["family"] not in seen:
            seen.add(s["family"])
            s["example"] = True
        s["example_dir"] = examples
    print(f"{len(scns)} scenarios, running on {a.jobs} processes ...", flush=True)
    # spawn, not fork: forking while OpenCV's worker threads are running can deadlock on Linux
    with get_context("spawn").Pool(a.jobs) as pool:
        outs = []
        for i, o in enumerate(pool.imap_unordered(run_one, scns), 1):
            outs.append(o)
            if i % 10 == 0 or i == len(scns):
                print(f"  {i}/{len(scns)}", flush=True)
    fams = write_report(scns, outs, os.path.join(HERE, rnd["md"]), os.path.join(HERE, rnd["json"]),
                        time.time() - t0, rnd)
    for fam, f in fams.items():
        print(f"{fam:24s} edited flagged {f['mod_flagged']}/{f['mod_n']}  exact {f['mod_exact']}/{f['mod_n']}  "
              f"unedited wrong {f['unmod_presence_wrong']}/{f['unmod_n']}  false flags {f['unmod_false_flag']}")
    print(f"done in {(time.time() - t0) / 60:.1f} min -> benchmark/{rnd['md']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
