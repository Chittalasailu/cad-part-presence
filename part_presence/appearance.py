"""Appearance consistency between instances of the same part type.

An assembly usually has several copies of the same part (five front nuts,
five washers, four plate bolts). In the photo, copies that are really there
look alike: same metal, similar brightness, a similar amount of surface
detail. A copy that is missing shows something else instead (paint, a
hole, clutter, a marker scribble), so it stands out from its siblings.

This cue complements the outline test: clutter can create enough edges to
fake an outline, but it rarely looks like the other copies of the part.
"""
from __future__ import annotations

import re
from typing import Dict

import cv2
import numpy as np

FEATURES = ("L", "a", "b", "L_spread", "edge_density")
# minimum spread used when normalising, so near-identical siblings do not
# turn tiny lighting differences into large outlier scores
FLOORS = np.array([12.0, 5.0, 5.0, 10.0, 0.20])


def part_type(name: str) -> str:
    """'large_washer_3' -> 'large_washer', 'hex nut ..._BRep_1.019' -> 'hex nut ..._BRep_1'.

    Only an index set off by a separator is stripped: 'Bolt_M8' and 'Bolt_M10' are different types.
    """
    t = re.sub(r"[\s_\-\.]+\d+$", "", name.strip())
    return t.lower() or name.lower()


def region_features(real_lab: np.ndarray, mag: np.ndarray, tau: float, mask: np.ndarray,
                    shift: tuple, diameter: float) -> np.ndarray | None:
    H, W = mask.shape
    dx, dy = int(round(shift[0])), int(round(shift[1]))
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    m = cv2.warpAffine(mask.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST)
    k = max(1, int(round(0.08 * diameter)))
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0
    if m.sum() < 25:
        return None
    px = real_lab[m]
    L = px[:, 0]
    q75, q25 = np.percentile(L, [75, 25])
    return np.array([np.median(L), np.median(px[:, 1]), np.median(px[:, 2]),
                     q75 - q25, float((mag[m] >= tau).mean())], np.float32)


def _group_of(v, feats, names, areas):
    t = part_type(names[v])
    return [u for u in feats if part_type(names[u]) == t and 0.5 <= areas[u] / max(areas[v], 1) <= 2.0]


def _robust_z(f, P):
    med = np.median(P, 0)
    mad = 1.4826 * np.median(np.abs(P - med), 0)
    return np.abs(f - med) / np.maximum(mad, FLOORS)


def sibling_outlier_scores(feats: Dict[int, np.ndarray], names: Dict[int, str],
                           areas: Dict[int, int], z_exclude: float = 3.0) -> Dict[int, dict]:
    """Robust z-score of each part against the other copies of its type.

    Group = parts of the same type whose visible area is within 2x, so a
    sliver seen edge-on is not compared with a part seen face-on.

    Two passes, so that one bad copy cannot distort the reference:
      1. score every copy against the median of the whole group (needs >= 3
         copies; the median ignores a single odd one out);
      2. score each copy against the other copies that looked normal in pass 1
         (needs >= 2 of them; otherwise the cue is reported as unavailable).
    This assumes most copies of a part are fitted, which is the normal case
    on an assembly line. If most copies are missing, the outline cue still
    applies.
    """
    pass1: Dict[int, float] = {}
    for v, f in feats.items():
        grp = _group_of(v, feats, names, areas)
        if len(grp) >= 3:
            pass1[v] = float(_robust_z(f, np.stack([feats[u] for u in grp])).max())

    out: Dict[int, dict] = {}
    for v, f in feats.items():
        grp = _group_of(v, feats, names, areas)
        peers = [u for u in grp if u != v and pass1.get(u, np.inf) <= z_exclude]
        if v not in pass1 or len(peers) < 2:
            out[v] = {"available": False, "peers": [int(u) for u in peers]}
            continue
        z = _robust_z(f, np.stack([feats[u] for u in peers]))
        out[v] = {"available": True, "peers": [int(u) for u in peers],
                  "z": {k: round(float(x), 2) for k, x in zip(FEATURES, z)},
                  "outlier_score": round(float(z.max()), 2),
                  "worst_feature": FEATURES[int(np.argmax(z))]}
    return out
