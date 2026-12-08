"""Check which CAD parts are present / absent in real photos.

Batch mode (every case folder under --data):
    python run.py --data data --out outputs

Single image:
    python run.py --real photo.jpeg --cad part_CAD.png --mask part_Mask.png \
                  --json part_PartNamesToPixelMap.json --out outputs/single

Each real image produces, in <out>/<case>/:
    <stem>_real_annotated.jpg   parts on the photo (green present, red dashed + hatched absent)
    <stem>_cad_annotated.jpg    parts on the CAD image (same colours)
    <stem>_absent_only.jpg      only the missing parts, highlighted on the photo
    <stem>_panel.jpg            CAD | photo side by side with the full part table
    <stem>_results.json         every part with status, confidence and scores
plus <out>/summary.csv and <out>/report.html for all images.

Settings can be overridden with --config settings.json, a JSON object whose
keys are fields of part_presence.detector.Config, for example
    {"outline_threshold": 0.28, "appearance_z": 3.5}
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time

from part_presence.detector import ABSENT, Config, PresenceDetector
from part_presence.io_utils import InputError, TestCase, discover_cases, imwrite
from part_presence.report import write_csv, write_html, write_json
from part_presence.visualize import make_outputs


def process(case: TestCase, out_root: str, cfg: Config, entries: list, rows: list) -> None:
    out_dir = os.path.join(out_root, case.name)
    os.makedirs(out_dir, exist_ok=True)
    for real_path in case.real_paths:
        stem = os.path.splitext(os.path.basename(real_path))[0]
        t0 = time.time()
        result, ctx = PresenceDetector(cfg).detect(real_path, case.cad_path, case.mask_path, case.json_path)
        imgs = make_outputs(ctx, result, f"{case.name}/{stem}")
        files = {}
        for name, img in imgs.items():
            fn = f"{stem}_{name}.jpg"
            imwrite(os.path.join(out_dir, fn), img, quality=90)
            files[name] = f"{case.name}/{fn}"
        write_json(result, os.path.join(out_dir, f"{stem}_results.json"))
        entries.append({"case": case.name, "image": os.path.basename(real_path), "result": result, "files": files})
        rows.append((case.name, os.path.basename(real_path), result))

        s = result.summary()
        print(f"[{case.name}] {os.path.basename(real_path)}: present={s['PRESENT']} absent={s['ABSENT']} "
              f"not_visible={s['NOT_VISIBLE']}  ({time.time() - t0:.1f}s)")
        for w in result.input_check.get("warnings", []):
            print(f"      WARNING: {w}")
        for p in result.parts:
            if p.status == ABSENT:
                print(f"      MISSING: #{p.value} {p.name}")


def _typed(key, value, default, source):
    """A config value of the same kind as the default, or an InputError naming the setting."""
    def is_num(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    if isinstance(default, bool):
        ok = isinstance(value, bool)
    elif isinstance(default, int):
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif isinstance(default, float):
        ok = is_num(value)
        value = float(value) if ok else value
    elif isinstance(default, tuple):
        ok = isinstance(value, list) and len(value) == len(default) and all(is_num(x) for x in value)
        value = tuple(value) if ok else value
    else:
        ok = True
    if not ok:
        raise InputError(f"Setting {key!r} in {source} must be like {default!r}, got {value!r}")
    return value


def build_config(a) -> Config:
    cfg = Config(register=not a.no_register)
    if a.config:
        with open(a.config, "r", encoding="utf-8") as f:
            overrides = json.load(f)
        if not isinstance(overrides, dict):
            raise InputError(f"{a.config} must hold a JSON object of setting: value")
        known = {fl.name for fl in dataclasses.fields(Config)}
        unknown = sorted(set(overrides) - known)
        if unknown:
            raise InputError(f"Unknown setting(s) in {a.config}: {unknown}. Valid: {sorted(known)}")
        for k, v in overrides.items():
            setattr(cfg, k, _typed(k, v, getattr(cfg, k), a.config))
    if a.outline_threshold is not None:
        cfg.outline_threshold = a.outline_threshold
    if a.appearance_z is not None:
        cfg.appearance_z = a.appearance_z
    return cfg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="folder with one sub-folder per case")
    ap.add_argument("--real", nargs="+", help="real photo(s)")
    ap.add_argument("--cad", help="CAD render")
    ap.add_argument("--mask", help="label mask rendered from the CAD model")
    ap.add_argument("--json", help="part name -> pixel value map")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--config", help="JSON file with Config overrides")
    ap.add_argument("--no-register", action="store_true", help="skip CAD-to-photo alignment")
    ap.add_argument("--outline-threshold", type=float, default=None)
    ap.add_argument("--appearance-z", type=float, default=None)
    a = ap.parse_args(argv)

    try:
        cfg = build_config(a)
        if a.real:
            if not (a.cad and a.mask and a.json):
                ap.error("--real needs --cad, --mask and --json")
            cases = [TestCase(name=os.path.splitext(os.path.basename(a.cad))[0], cad_path=a.cad,
                              mask_path=a.mask, json_path=a.json, real_paths=a.real)]
        else:
            cases = discover_cases(a.data or "data")
            if not cases:
                print(f"No complete case found under {a.data or 'data'}", file=sys.stderr)
                return 1

        os.makedirs(a.out, exist_ok=True)
        entries, rows = [], []
        for c in cases:
            process(c, a.out, cfg, entries, rows)
    except (InputError, FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Input problem: {e}", file=sys.stderr)
        return 2

    write_csv(rows, os.path.join(a.out, "summary.csv"))
    write_html(entries, os.path.join(a.out, "report.html"))
    print(f"\nWrote {len(entries)} result set(s) to {os.path.abspath(a.out)} (open report.html)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
