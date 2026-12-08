"""Compare results in <out>/ with data/ground_truth.json.

    python evaluate.py --out outputs --gt data/ground_truth.json

Only parts the detector could judge (PRESENT / ABSENT) are scored; parts
hidden in the CAD view are counted separately.

It also reports how far each decision threshold can move before any
decision on these images changes (re-deciding from the stored scores), and
counts placement false alarms (every part in the supplied photos is where
the CAD puts it).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--gt", default=os.path.join("data", "ground_truth.json"))
    a = ap.parse_args()
    with open(a.gt, encoding="utf-8") as f:
        gt = {k: set(v) for k, v in json.load(f).items() if not k.startswith("_")}

    tp = tn = fp = fn = nv = pfa = pcj = pok = no_result = 0
    scored = []   # (outline_score, appearance_z, truly_absent) for the sensitivity sweep
    for key, missing in gt.items():
        case, img = key.split("/")
        path = os.path.join(a.out, case, os.path.splitext(img)[0] + "_results.json")
        if not os.path.exists(path):
            print(f"{key:36s} ERROR: no result file {path}")
            no_result += 1
            continue
        with open(path, encoding="utf-8") as f:
            res = json.load(f)
        errs = []
        reported = {p["value"] for p in res["parts"]}
        for v in sorted(missing - reported):
            fn += 1
            errs.append(f"#{v} is missing in the photo but not in the results")
        for p in res["parts"]:
            if p["status"] == "NOT_VISIBLE":
                nv += 1
                if p["value"] in missing:
                    fn += 1
                    errs.append(f"#{p['value']} is missing but hidden in the CAD view")
                continue
            truth_absent = p["value"] in missing
            pred_absent = p["status"] == "ABSENT"
            scored.append((p["outline_score"], p["appearance_z"], truth_absent))
            if p.get("placement") in ("MISPLACED", "WRONG_SIZE"):
                pfa += 1
                errs.append(f"#{p['value']} {p['name']}: placement {p['placement']}, it is where the CAD puts it")
            pcj += p.get("placement") == "CANNOT_JUDGE"
            pok += p.get("placement") == "OK"
            if truth_absent and pred_absent:
                tp += 1
            elif not truth_absent and not pred_absent:
                tn += 1
            elif pred_absent:
                fp += 1
                errs.append(f"#{p['value']} {p['name']}: reported ABSENT, is present")
            else:
                fn += 1
                errs.append(f"#{p['value']} {p['name']}: reported PRESENT, is missing")
        print(f"{key:36s} {'OK' if not errs else 'ERRORS: ' + '; '.join(errs)}")

    n = tp + tn + fp + fn
    print(f"\nJudged parts: {n}   correct: {tp + tn}   accuracy: {(tp + tn) / max(n, 1):.3f}")
    print(f"Missing parts found: {tp}/{tp + fn}   false alarms: {fp}   hidden in CAD view (not judged): {nv}")
    print(f"Placement: false alarms {pfa}   OK {pok}   CANNOT_JUDGE {pcj}")
    if no_result:
        print(f"Result files missing for {no_result} of {len(gt)} images: run run.py first")
    if scored:
        sensitivity(scored)
    return 0 if fp + fn + pfa + no_result == 0 and n > 0 else 1


def sensitivity(scored, outline_default=0.30, z_default=3.0, outline_strong=0.70):
    """Range of each threshold (the other at its default) that keeps every decision correct.

    Approximate: appearance z exists only for parts that passed the outline
    test in the actual run, so lowering the outline threshold cannot add
    appearance evidence that was never computed.
    """
    def errors(t, zt):
        n = 0
        for e, z, absent in scored:
            pred = e < t or (z is not None and z > zt and e < outline_strong)
            n += pred != absent
        return n

    def interval(values, f):
        ok = [v for v in values if f(v) == 0]
        if not ok:
            return None
        # contiguous run around the default
        return min(ok), max(ok)

    ts = [round(x, 2) for x in np.arange(0.05, 0.701, 0.01)]
    zs = [round(x, 2) for x in np.arange(1.0, 10.01, 0.05)]
    ti = interval(ts, lambda t: errors(t, z_default))
    zi = interval(zs, lambda z: errors(outline_default, z))
    print()
    print("Threshold sensitivity on these images (other threshold at its default):")
    print(f"  outline_threshold: all decisions correct for {ti[0]:.2f} .. {ti[1]:.2f} (default {outline_default})"
          if ti else "  outline_threshold: no error-free value")
    print(f"  appearance_z:      all decisions correct for {zi[0]:.2f} .. {zi[1]:.2f} (default {z_default})"
          if zi else "  appearance_z: no error-free value")


if __name__ == "__main__":
    raise SystemExit(main())
