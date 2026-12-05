"""Loading images, the part map JSON, and discovering test cases on disk."""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List

import cv2
import numpy as np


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
    """Read an image as 8-bit BGR, dropping alpha. Handles non-ASCII paths on Windows."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"Could not read image: {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = img[..., :3]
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

    The stencil value can be stored as a gray image or in one channel of an
    RGB image (in the supplied data it is the red channel, the others are 0).
    We take the channel that actually carries values; if several do, we take
    the maximum so a gray-replicated mask also works.
    """
    data = np.fromfile(path, dtype=np.uint8)
    m = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise IOError(f"Could not read mask: {path}")
    if m.ndim == 3:
        m = m[..., :3]
        nonzero = [int(np.count_nonzero(m[..., c])) for c in range(3)]
        if sum(n > 0 for n in nonzero) == 1:
            m = m[..., int(np.argmax(nonzero))]
        else:
            m = m.max(axis=2)
    return m.astype(np.int32)


def load_part_map(path: str) -> List[Part]:
    """Parse <>_PartNamesToPixelMap.json.

    Accepted layouts:
      {"<mask file>": [{"Name": ..., "StencilValue": ...}, ...]}
      [{"Name": ..., "StencilValue": ...}, ...]
      {"<part name>": <pixel value>, ...}
    """
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)

    entries = None
    if isinstance(data, list):
        entries = data
    elif isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list)]
        if lists:
            entries = [e for lst in lists for e in lst]
        elif all(isinstance(v, (int, float)) for v in data.values()):
            return [Part(name=k, value=int(v)) for k, v in data.items()]
    if entries is None:
        raise ValueError(f"Unrecognised part-map layout in {path}")

    parts: List[Part] = []
    for e in entries:
        name = e.get("Name") or e.get("name") or e.get("PartName")
        val = e.get("StencilValue", e.get("PixelValue", e.get("value")))
        if name is None or val is None:
            continue
        parts.append(Part(name=str(name), value=int(val), node_id=int(e.get("NodeId", 0))))
    return parts


def _first(patterns: List[str], folder: str) -> str | None:
    for p in patterns:
        hits = sorted(glob.glob(os.path.join(folder, p)))
        if hits:
            return hits[0]
    return None


def discover_case(folder: str) -> TestCase:
    """Find CAD / mask / json / real images in one folder.

    Supports the naming in the task statement (<>_Real.jpeg, <>_CAD.png,
    <>_Mask.png, <>_PartNamesToPixelMap.json) and the naming used in the
    shared data (BG_* = real photo, FG_* = CAD render, Mask_* = mask).
    """
    cad = _first(["*_CAD.*", "*CAD*.png", "FG_*.*"], folder)
    mask = _first(["*_Mask.*", "*Mask*.*"], folder)
    js = _first(["*PartNamesToPixelMap*.json", "*.json"], folder)
    reals = sorted(set(glob.glob(os.path.join(folder, "*_Real.*")) +
                       glob.glob(os.path.join(folder, "*Real*.jp*g")) +
                       glob.glob(os.path.join(folder, "BG_*.*"))))
    missing = [n for n, v in (("CAD image", cad), ("mask", mask), ("part json", js)) if v is None]
    if missing or not reals:
        raise FileNotFoundError(f"{folder}: missing {missing or ['real image']}")
    return TestCase(name=os.path.basename(os.path.normpath(folder)), cad_path=cad,
                    mask_path=mask, json_path=js, real_paths=reals)


def discover_cases(root: str) -> List[TestCase]:
    """Every sub-folder (or the folder itself) that holds a complete case."""
    cases = []
    candidates = [root] + sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d))
    for d in candidates:
        try:
            cases.append(discover_case(d))
        except FileNotFoundError:
            continue
    return cases


def palette(n: int, seed: int = 7) -> Dict[int, tuple]:
    rng = np.random.RandomState(seed)
    return {i: tuple(int(c) for c in rng.randint(60, 255, 3)) for i in range(n)}
