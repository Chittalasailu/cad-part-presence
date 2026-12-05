"""Compare results in <out>/ with data/ground_truth.json.

    python evaluate.py --out outputs --gt data/ground_truth.json

Only parts the detector could judge (PRESENT / ABSENT) are scored; parts
hidden in the CAD view are counted separately.
"""
from __future__ import annotations

import argparse
import json
import os


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--gt", default=os.path.join("data", "ground_truth.json"))
    a = ap.parse_args()
    with open(a.gt, encoding="utf-8") as f:
        gt = {k: set(v) for k, v in json.load(f).items() if not k.startswith("_")}

    tp = tn = fp = fn = nv = 0
    for key, missing in gt.items():
        case, img = key.split("/")
        path = os.path.join(a.out, case, os.path.splitext(img)[0] + "_results.json")
        if not os.path.exists(path):
            print(f"{key}: no result file")
            continue
        with open(path, encoding="utf-8") as f:
            res = json.load(f)
        errs = []
        for p in res["parts"]:
            if p["status"] == "NOT_VISIBLE":
                nv += 1
                if p["value"] in missing:
                    errs.append(f"#{p['value']} is missing but hidden in the CAD view")
                continue
            truth_absent = p["value"] in missing
            pred_absent = p["status"] == "ABSENT"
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
    return 0 if fp + fn == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
