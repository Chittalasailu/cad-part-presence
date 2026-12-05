"""Regression check on the supplied test cases against data/ground_truth.json (about 45 s).

Skipped when the data folder is not present. Run only the fast tests with
    python -m pytest -m "not slow"
"""
import json
import os

import pytest

from part_presence.detector import ABSENT, NOT_VISIBLE, PresenceDetector
from part_presence.io_utils import discover_cases

ROOT = os.path.join(os.path.dirname(__file__), os.pardir, "data")
GT = os.path.join(ROOT, "ground_truth.json")


def _cases():
    if not os.path.exists(GT):
        return []
    with open(GT, encoding="utf-8") as f:
        gt = {k: set(v) for k, v in json.load(f).items() if not k.startswith("_")}
    out = []
    for case in discover_cases(ROOT):
        for real in case.real_paths:
            key = f"{case.name}/{os.path.basename(real)}"
            if key in gt:
                out.append(pytest.param(case, real, gt[key], id=key))
    return out


@pytest.mark.slow
@pytest.mark.parametrize("case,real,missing", _cases())
def test_matches_ground_truth(case, real, missing):
    res = PresenceDetector().run(real, case.cad_path, case.mask_path, case.json_path)
    judged = {p.value: p.status for p in res.parts if p.status != NOT_VISIBLE}
    found = {v for v, s in judged.items() if s == ABSENT}
    assert found == missing & set(judged), res.summary()
    flags = [p for p in res.parts if p.placement in ("MISPLACED", "WRONG_SIZE")]
    assert not flags, flags     # every part in these photos sits where the CAD puts it
