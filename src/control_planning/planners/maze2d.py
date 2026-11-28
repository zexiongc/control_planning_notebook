"""Shared 2-D maze geometry for hovercraft kinodynamic demos."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grid_map import RectObstacle


@dataclass(frozen=True)
class Maze2D:
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    walls: tuple[RectObstacle, ...]
    start: tuple[float, float, float]  # x, y, θ
    goal: tuple[float, float]  # x, y
    goal_radius: float = 0.55


# Outer boundary + internal walls (axis-aligned boxes).
HOVERCRAFT_MAZE = Maze2D(
    xmin=0.0,
    xmax=12.0,
    ymin=0.0,
    ymax=9.0,
    start=(1.2, 1.2, 0.0),
    goal=(10.5, 7.5),
    goal_radius=0.6,
    walls=(
        # Border (thick walls)
        RectObstacle(-0.3, 12.3, -0.3, 0.3),
        RectObstacle(-0.3, 12.3, 8.7, 9.3),
        RectObstacle(-0.3, 0.3, -0.3, 9.3),
        RectObstacle(11.7, 12.3, -0.3, 9.3),
        # Internal baffles
        RectObstacle(2.5, 3.1, 0.0, 6.0),
        RectObstacle(3.1, 6.5, 5.4, 6.0),
        RectObstacle(5.0, 5.6, 2.0, 5.4),
        RectObstacle(5.6, 9.0, 2.0, 2.6),
        RectObstacle(8.4, 9.0, 2.6, 7.2),
        RectObstacle(6.5, 8.4, 6.6, 7.2),
        RectObstacle(9.5, 11.7, 4.0, 4.6),
        RectObstacle(10.2, 10.8, 4.6, 7.0),
    ),
)


def point_in_wall(x: float, y: float, maze: Maze2D, radius: float = 0.0) -> bool:
    """True if a disc of ``radius`` centered at (x,y) hits any wall or leaves bounds."""
    if x - radius < maze.xmin or x + radius > maze.xmax:
        return True
    if y - radius < maze.ymin or y + radius > maze.ymax:
        return True
    for w in maze.walls:
        # Expand wall by radius (AABB inflate).
        if (w.xmin - radius) <= x <= (w.xmax + radius) and (w.ymin - radius) <= y <= (w.ymax + radius):
            # Corner-aware: for AABB-circle, check closest point distance.
            cx = float(np.clip(x, w.xmin, w.xmax))
            cy = float(np.clip(y, w.ymin, w.ymax))
            if (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius + 1e-12:
                return True
    return False


def trajectory_free(states: np.ndarray, maze: Maze2D, radius: float) -> bool:
    for s in states:
        if point_in_wall(float(s[0]), float(s[1]), maze, radius):
            return False
    return True
