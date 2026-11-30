"""Procedural 3D spiral galaxy geometry for the optional face-free `pure_nebula` bubble style."""

from __future__ import annotations

import math
import numpy as np


def build_spiral_galaxy() -> dict[str, np.ndarray]:
    """Pure Nebula: 3D tilted twin-arm logarithmic spiral galaxy with bright galactic core."""
    rng = np.random.default_rng(6067)
    n_arm = 7600
    arm_idx = rng.integers(0, 2, n_arm)
    r = (0.08 + 0.96 * np.power(rng.uniform(0.0, 1.0, n_arm), 0.85)).astype(np.float32)
    base_ang = arm_idx * math.pi + 3.4 * np.log(r + 0.16)
    spread = (0.14 + 0.34 * r) * rng.normal(0.0, 1.0, n_arm).astype(np.float32)
    ang = (base_ang + spread).astype(np.float32)
    x = r * np.cos(ang)
    z = r * np.sin(ang)
    y = rng.normal(0.0, 0.025 + 0.12 * np.exp(-((r / 0.28) ** 2)), n_arm).astype(np.float32)
    core_w = np.exp(-((r / 0.34) ** 2)).astype(np.float32)
    star_w = (0.35 + 0.85 * np.power(rng.uniform(0.0, 1.0, n_arm), 1.5) + 0.75 * core_w).astype(np.float32)

    n_bulge = 1800
    br = (0.24 * np.power(rng.uniform(0.0, 1.0, n_bulge), 0.7)).astype(np.float32)
    ba = rng.uniform(0.0, 2.0 * math.pi, n_bulge).astype(np.float32)
    be = np.arcsin(rng.uniform(-1.0, 1.0, n_bulge)).astype(np.float32)
    bx = br * np.cos(be) * np.cos(ba)
    by = br * 0.65 * np.sin(be)
    bz = br * np.cos(be) * np.sin(ba)
    bw = (0.85 + 0.65 * (1.0 - br / 0.25)).astype(np.float32)
    bc = np.ones(n_bulge, dtype=np.float32)

    return {
        "x": np.concatenate([x, bx]).astype(np.float32),
        "y": np.concatenate([y, by]).astype(np.float32),
        "z": np.concatenate([z, bz]).astype(np.float32),
        "r": np.concatenate([r, br]).astype(np.float32),
        "w": np.concatenate([star_w, bw]).astype(np.float32),
        "core_w": np.concatenate([core_w, bc]).astype(np.float32),
    }
