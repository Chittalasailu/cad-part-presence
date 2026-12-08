"""Loading images, the part map JSON, and discovering test cases on disk."""
from __future__ import annotations

import glob
import json
import os
import warnings
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, List

import cv2
import numpy as np


class InputError(ValueError):
    """The supplied files cannot be used as given (wrong format, inconsistent)."""


@dataclass
class Part:
    name: str
    value: int          # pixel (stencil) value of the part in the mask
    node_id: int = 0


@dataclass
class TestCase:
    name: str
    cad_path: str
    mask_path: str
    json_path: str
    real_paths: List[str] = field(default_factory=list)


def imread_bgr(path: str) -> np.ndarray:
    """Read an image as 8-bit BGR, dropping alpha. Handles non-ASCII paths on Windows.

    The EXIF orientation tag is applied, so a phone photo stored sideways is
    read upright, as it is displayed (IMREAD_UNCHANGED would ignore the tag).
    """
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH)
    if img is None:
        raise InputError(f"Could not read image: {path}")
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return np.ascontiguousarray(img)


def imwrite(path: str, img: np.ndarray, quality: int = 92) -> None:
    ext = os.path.splitext(path)[1].lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise IOError(f"Could not encode {path}")
    buf.tofile(path)


def read_label_mask(path: str) -> np.ndarray:
    """Return a 2-D int32 label image.

    The pixel value of a part can be stored
      * in a single-channel image (8 or 16 bit),
      * in one channel of a colour image, the others being 0 (the supplied
        data uses the red channel), or
      * replicated in all channels (a grey image saved as RGB).
    A colour-coded mask, where each part has its own RGB colour, cannot be
    matched to the integer values in the JSON, so it is rejected with an
    explanation instead of being silently merged into wrong labels.
    """
    data = np.fromfile(path, dtype=np.uint8)
    m = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise InputError(f"Could not read mask: {path}")
    if m.ndim == 2:
        return m.astype(np.int32)
    m = m[..., :3]
    used = [c for c in range(3) if np.any(m[..., c])]
    if len(used) == 0:
        return np.zeros(m.shape[:2], np.int32)
    if len(used) == 1:
        return m[..., used[0]].astype(np.int32)
    if all(np.array_equal(m[..., used[0]], m[..., c]) for c in used[1:]):
        return m[..., used[0]].astype(np.int32)
    raise InputError(
        f"{os.path.basename(path)} looks colour-coded (several channels carry different values). "
        "Expected the part's pixel value in a single channel or as grey. Convert the mask so each "
        "pixel holds the part's StencilValue from the JSON.")


def load_part_map(path: str) -> List[Part]:
    """Parse <>_PartNamesToPixelMap.json.

    Accepted layouts:
      {"<mask file>": [{"Name": ..., "StencilValue": ...}, ...]}
      [{"Name": ..., "StencilValue": ...}, ...]
      {"<part name>": <pixel value>, ...}
    Two parts with the same pixel value cannot be told apart in the mask, so
    that is reported as an error.
    """
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)

    entries = None
    parts: List[Part] = []
    if isinstance(data, list):
        entries = data
    elif isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list)]
        if lists:
            entries = [e for lst in lists for e in lst]
        elif data and all(isinstance(v, (int, float)) for v in data.values()):
            parts = [Part(name=k, value=int(v)) for k, v in data.items()]
    if entries is None and not parts:
        raise InputError(f"Unrecognised part-map layout in {path}")

    for e in entries or []:
        if not isinstance(e, dict):
            continue
        name = e.get("Name") or e.get("name") or e.get("PartName")
        val = e.get("StencilValue", e.get("PixelValue", e.get("value")))
        if name is None or val is None:
            continue
        parts.append(Part(name=str(name), value=int(val), node_id=int(e.get("NodeId", 0))))

    if not parts:
        raise InputError(f"No parts found in {path}")
    bad = [p for p in parts if p.value <= 0]
    if bad:
        raise InputError(f"Pixel value must be > 0 (0 is background): {[(p.name, p.value) for p in bad]}")
    dup = {v: [p.name for p in parts if p.value == v] for v, n in Counter(p.value for p in parts).items() if n > 1}
    if dup:
        raise InputError(f"Parts share a pixel value and cannot be told apart in the mask: {dup}")
    return parts


def check_mask_against_parts(labels: np.ndarray, parts: Iterable[Part]) -> dict:
    """Compare the values in the mask with the values in the JSON.

    Returns a summary for the report. Raises if the two have nothing in
    common, which almost always means the wrong mask, the wrong channel, or
    the wrong JSON.
    """
    present = set(int(v) for v in np.unique(labels)) - {0}
    expected = {p.value for p in parts}
    found = expected & present
    if not found:
        raise InputError(
            f"None of the {len(expected)} pixel values in the JSON occur in the mask "
            f"(mask values: {sorted(present)[:20]}). Check that the mask and JSON belong together.")
    return {"json_values": len(expected), "found_in_mask": len(found),
            "mask_values_not_in_json": sorted(present - expected)}


def _first(patterns: List[str], folder: str) -> str | None:
    for p in patterns:
        hits = sorted(glob.glob(os.path.join(folder, p)))
        if hits:
            return hits[0]
    return None


IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def _discover_prefixed(folder: str) -> List[TestCase]:
    """Task naming: every <prefix>_CAD.* is its own case, paired only with files of the same prefix.

    A folder may hold several parts (a_CAD.png, b_CAD.png, ...); each photo must be
    checked against its own CAD render, mask and part map, never another part's.
    """
    cads = sorted(p for p in glob.glob(os.path.join(folder, "*_CAD.*")) if p.lower().endswith(IMAGE_EXT))
    folder_name = os.path.basename(os.path.normpath(folder))
    cases = []
    for cad in cads:
        prefix = os.path.basename(cad).rsplit("_CAD.", 1)[0]
        esc = glob.escape(prefix)
        mask = _first([f"{esc}_Mask.*"], folder)
        js = _first([f"{esc}_PartNamesToPixelMap.json", f"{esc}*.json"], folder)
        reals = sorted(r for r in glob.glob(os.path.join(folder, f"{esc}_Real*.*")) if r.lower().endswith(IMAGE_EXT))
        missing = [n for n, v in (("mask", mask), ("part json", js)) if v is None] + ([] if reals else ["real image"])
        if missing:
            warnings.warn(f"{cad}: no matching {', '.join(missing)} with prefix '{prefix}', skipped")
            continue
        name = folder_name if len(cads) == 1 else f"{folder_name}_{prefix}"
        cases.append(TestCase(name=name, cad_path=cad, mask_path=mask, json_path=js, real_paths=reals))
    return cases


def discover_case(folder: str) -> List[TestCase]:
    """Find the cases (CAD / mask / json / real images) in one folder.

    Supports the naming in the task statement (<>_Real.jpeg, <>_CAD.png,
    <>_Mask.png, <>_PartNamesToPixelMap.json), where files are paired by their
    <> prefix, and the naming used in the shared data (BG_* = real photo,
    FG_* = CAD render, Mask_* = mask), one case per folder.
    """
    if glob.glob(os.path.join(folder, "*_CAD.*")):
        cases = _discover_prefixed(folder)
        if not cases:
            raise FileNotFoundError(f"{folder}: no <>_CAD file with a matching mask, json and real image")
        return cases
    cad = _first(["*CAD*.png", "FG_*.*"], folder)
    mask = _first(["*_Mask.*", "*Mask*.*"], folder)
    js = _first(["*PartNamesToPixelMap*.json", "*.json"], folder)
    reals = sorted(set(glob.glob(os.path.join(folder, "*_Real.*")) +
                       glob.glob(os.path.join(folder, "*Real*.jp*g")) +
                       glob.glob(os.path.join(folder, "BG_*.*"))))
    reals = [r for r in reals if r.lower().endswith(IMAGE_EXT)]
    missing = [n for n, v in (("CAD image", cad), ("mask", mask), ("part json", js)) if v is None]
    if missing or not reals:
        raise FileNotFoundError(f"{folder}: missing {missing or ['real image']}")
    return [TestCase(name=os.path.basename(os.path.normpath(folder)), cad_path=cad,
                     mask_path=mask, json_path=js, real_paths=reals)]


def discover_cases(root: str) -> List[TestCase]:
    """Every sub-folder (or the folder itself) that holds complete cases."""
    cases = []
    candidates = [root] + sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d))
    for d in candidates:
        try:
            cases.extend(discover_case(d))
        except FileNotFoundError:
            continue
    return cases
