"""Chronological study protocols with inclusive one-based week boundaries."""

SPLITS = {  # 1-based inclusive week ranges
    "official": {"fit": (1, 44), "val": (45, 48), "calib": (49, 52), "eval": (53, 64)},
    "official_tune": {"fit": (23, 44), "val": (45, 48), "calib": (49, 52), "eval": (53, 64)},
    "origin1": {"fit": (1, 8), "val": (9, 10), "calib": (11, 12), "eval": (13, 32)},
    "origin2": {"fit": (33, 40), "val": (41, 42), "calib": (43, 44), "eval": (45, 64)},
    "longgap": {"fit": (1, 8), "val": (9, 10), "calib": (11, 12), "eval": (13, 64)},
}
