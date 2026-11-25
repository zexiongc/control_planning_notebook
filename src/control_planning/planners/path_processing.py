"""Path smoothing and time parameterization for tracking demos."""

from __future__ import annotations

from typing import Callable

import numpy as np


CollisionSegFn = Callable[[np.ndarray, np.ndarray], bool]


def path_length(path: np.ndarray) -> float:
    if len(path) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


def shortcut_smooth(
    path: np.ndarray,
    segment_in_collision: CollisionSegFn,
    iterations: int = 200,
    seed: int = 0,
) -> np.ndarray:
    """Random shortcutting: try to replace subpaths with collision-free lines."""
    if len(path) < 3:
        return np.asarray(path, dtype=float).copy()
    rng = np.random.default_rng(seed)
    pts = [np.asarray(p, dtype=float) for p in path]
    for _ in range(iterations):
        if len(pts) < 3:
            break
        i, j = sorted(rng.choice(len(pts), size=2, replace=False))
        if j <= i + 1:
            continue
        if not segment_in_collision(pts[i], pts[j]):
            pts = pts[: i + 1] + pts[j:]
    return np.asarray(pts)


def densify(path: np.ndarray, spacing: float) -> np.ndarray:
    """Insert waypoints so consecutive points are at most ``spacing`` apart."""
    if len(path) == 0:
        return path.copy()
    out = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        dist = np.linalg.norm(b - a)
        n = max(1, int(np.ceil(dist / spacing)))
        for k in range(1, n + 1):
            out.append(a + (k / n) * (b - a))
    return np.asarray(out)


def time_parameterize(
    path: np.ndarray,
    v_max: float,
    dt: float,
    a_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Constant-speed (with optional trapezoidal accel) parameterization.

    Returns ``t, positions (N,d), velocities (N,d)`` sampled at ``dt``.
    For simplicity uses constant speed ``v_max`` along the arc (no reverse).
    """
    path = densify(np.asarray(path, dtype=float), spacing=max(v_max * dt, 1e-3))
    if len(path) < 2:
        return np.array([0.0]), path, np.zeros_like(path)

    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    if total < 1e-9:
        return np.array([0.0]), path[:1], np.zeros((1, path.shape[1]))

    # Constant speed profile (a_max reserved for future trapezoid).
    speed = v_max if a_max is None else min(v_max, np.sqrt(max(a_max * total, 0.0)))
    T = total / speed
    t = np.arange(0.0, T + 0.5 * dt, dt)
    if t[-1] < T:
        t = np.append(t, T)
    s_query = np.clip(speed * t, 0.0, total)
    pos = np.zeros((len(t), path.shape[1]))
    vel = np.zeros_like(pos)
    for i, sq in enumerate(s_query):
        j = int(np.searchsorted(s, sq, side="right") - 1)
        j = min(max(j, 0), len(seg) - 1)
        ds = seg[j]
        alpha = 0.0 if ds < 1e-12 else (sq - s[j]) / ds
        pos[i] = path[j] + alpha * (path[j + 1] - path[j])
        direction = path[j + 1] - path[j]
        nrm = np.linalg.norm(direction)
        vel[i] = np.zeros_like(direction) if nrm < 1e-12 else speed * direction / nrm
    return t, pos, vel
