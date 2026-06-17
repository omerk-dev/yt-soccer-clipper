"""Team classification by kit color.

The kits in this footage are cleanly separable (white vs red, yellow keeper),
so a fast HSV heuristic on the torso region is enough for Phase 1. No model.
"""
from __future__ import annotations

import cv2
import numpy as np

# BGR draw colors per team label.
TEAM_COLORS = {
    "white": (255, 255, 255),
    "red": (40, 40, 230),
    "keeper": (0, 230, 230),
    "other": (160, 160, 160),
}


def _torso_patch(frame, xyxy):
    """Crop the upper-middle of the player box (shirt region)."""
    x1, y1, x2, y2 = map(int, xyxy)
    w, h = x2 - x1, y2 - y1
    if w <= 2 or h <= 4:
        return None
    tx1 = max(0, x1 + int(0.20 * w))
    tx2 = min(frame.shape[1], x2 - int(0.20 * w))
    ty1 = max(0, y1 + int(0.15 * h))
    ty2 = min(frame.shape[0], y1 + int(0.55 * h))
    if tx2 <= tx1 or ty2 <= ty1:
        return None
    return frame[ty1:ty2, tx1:tx2]


def classify_team(frame, xyxy) -> str:
    """Return one of: white, red, keeper, other."""
    patch = _torso_patch(frame, xyxy)
    if patch is None or patch.size == 0:
        return "other"

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0].reshape(-1).astype(np.int16)
    s = hsv[..., 1].reshape(-1)
    v = hsv[..., 2].reshape(-1)

    s_med = float(np.median(s))
    v_med = float(np.median(v))

    # Fractions of pixels matching each kit's hue/sat signature.
    red_frac = float((((h < 12) | (h > 168)) & (s > 70)).mean())
    yellow_frac = float(((h >= 20) & (h <= 38) & (s > 70)).mean())

    # White: bright, low saturation.
    if s_med < 55 and v_med > 140:
        return "white"
    if yellow_frac > 0.40:
        return "keeper"
    if red_frac > 0.33:
        return "red"
    # Fallback: leaning bright/desaturated -> white, else unknown.
    if v_med > 135 and s_med < 75:
        return "white"
    return "other"
