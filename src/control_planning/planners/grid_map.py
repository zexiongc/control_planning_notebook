"""2-D occupancy grid with axis-aligned rectangular obstacles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RectObstacle:
    """Axis-aligned box ``[xmin, xmax] × [ymin, ymax]`` (inclusive of edges)."""

    xmin: float
    xmax: float
    ymin: float
    ymax: float

    def contains(self, x: float, y: float) -> bool:
        return self.xmin <= x <= self.xmax and self.ymin <= y <= self.ymax


@dataclass
class GridMap:
    """Uniform grid over a rectangular world; True = free, False = occupied."""

    xmin: float
    xmax: float
    ymin: float
    ymax: float
    resolution: float
    obstacles: tuple[RectObstacle, ...] = ()

    def __post_init__(self) -> None:
        self.nx = int(np.floor((self.xmax - self.xmin) / self.resolution)) + 1
        self.ny = int(np.floor((self.ymax - self.ymin) / self.resolution)) + 1
        free = np.ones((self.ny, self.nx), dtype=bool)
        for j in range(self.ny):
            for i in range(self.nx):
                x, y = self.index_to_xy(i, j)
                if any(obs.contains(x, y) for obs in self.obstacles):
                    free[j, i] = False
        self.free = free

    def index_to_xy(self, i: int, j: int) -> tuple[float, float]:
        return self.xmin + i * self.resolution, self.ymin + j * self.resolution

    def xy_to_index(self, x: float, y: float) -> tuple[int, int]:
        i = int(np.round((x - self.xmin) / self.resolution))
        j = int(np.round((y - self.ymin) / self.resolution))
        return i, j

    def in_bounds(self, i: int, j: int) -> bool:
        return 0 <= i < self.nx and 0 <= j < self.ny

    def is_free_ij(self, i: int, j: int) -> bool:
        return self.in_bounds(i, j) and bool(self.free[j, i])

    def is_free_xy(self, x: float, y: float) -> bool:
        if not (self.xmin <= x <= self.xmax and self.ymin <= y <= self.ymax):
            return False
        return not any(obs.contains(x, y) for obs in self.obstacles)

    def neighbors8(self, i: int, j: int) -> list[tuple[int, int, float]]:
        """8-connected free neighbors with Euclidean step cost.

        Diagonal steps require both orthogonal side-cells free so the path
        cannot cut through an obstacle corner.
        """
        out: list[tuple[int, int, float]] = []
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                ni, nj = i + di, j + dj
                if not self.is_free_ij(ni, nj):
                    continue
                # Block corner-cutting: diagonal only if both adjacent orthos are free.
                if di != 0 and dj != 0:
                    if not self.is_free_ij(i + di, j) or not self.is_free_ij(i, j + dj):
                        continue
                cost = self.resolution * (np.sqrt(2.0) if di != 0 and dj != 0 else 1.0)
                out.append((ni, nj, cost))
        return out

    def segment_free(self, a: np.ndarray, b: np.ndarray, step: float | None = None) -> bool:
        """Collision check along the open segment from ``a`` to ``b``."""
        a = np.asarray(a, dtype=float).ravel()[:2]
        b = np.asarray(b, dtype=float).ravel()[:2]
        dist = float(np.linalg.norm(b - a))
        if dist < 1e-12:
            return self.is_free_xy(float(a[0]), float(a[1]))
        ds = self.resolution * 0.5 if step is None else step
        n = max(2, int(np.ceil(dist / ds)) + 1)
        for t in np.linspace(0.0, 1.0, n):
            p = (1.0 - t) * a + t * b
            if not self.is_free_xy(float(p[0]), float(p[1])):
                return False
        return True
