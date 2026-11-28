"""Grid path search: Dijkstra and A* (8-connected)."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np

from .grid_map import GridMap


@dataclass
class GridSearchResult:
    path_xy: np.ndarray  # (N, 2)
    explored_xy: np.ndarray  # visit order (M, 2)
    success: bool
    cost: float


@dataclass
class _Node:
    i: int
    j: int
    g: float
    f: float
    parent: tuple[int, int] | None = None

    def __lt__(self, other: _Node) -> bool:
        if self.f != other.f:
            return self.f < other.f
        return self.g < other.g


def _reconstruct(came_from: dict[tuple[int, int], tuple[int, int]], goal: tuple[int, int], grid: GridMap) -> np.ndarray:
    cur = goal
    cells = [cur]
    while cur in came_from:
        cur = came_from[cur]
        cells.append(cur)
    cells.reverse()
    return np.asarray([grid.index_to_xy(i, j) for i, j in cells], dtype=float)


def _heuristic(i: int, j: int, gi: int, gj: int, resolution: float) -> float:
    """Octile distance (admissible for 8-connected grids)."""
    dx = abs(i - gi)
    dy = abs(j - gj)
    return resolution * (dx + dy + (np.sqrt(2.0) - 2.0) * min(dx, dy))


def dijkstra(
    grid: GridMap,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
) -> GridSearchResult:
    """Uniform-cost search (Dijkstra) on the occupancy grid."""
    return _search(grid, start_xy, goal_xy, use_heuristic=False)


def astar(
    grid: GridMap,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
) -> GridSearchResult:
    """A* with octile heuristic on the occupancy grid."""
    return _search(grid, start_xy, goal_xy, use_heuristic=True)


def _search(
    grid: GridMap,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    use_heuristic: bool,
) -> GridSearchResult:
    si, sj = grid.xy_to_index(*start_xy)
    gi, gj = grid.xy_to_index(*goal_xy)
    if not grid.is_free_ij(si, sj) or not grid.is_free_ij(gi, gj):
        return GridSearchResult(np.zeros((0, 2)), np.zeros((0, 2)), False, float("inf"))

    h0 = _heuristic(si, sj, gi, gj, grid.resolution) if use_heuristic else 0.0
    open_heap: list[_Node] = [_Node(si, sj, 0.0, h0)]
    g_score: dict[tuple[int, int], float] = {(si, sj): 0.0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    closed: set[tuple[int, int]] = set()
    explored: list[tuple[float, float]] = []

    while open_heap:
        node = heapq.heappop(open_heap)
        key = (node.i, node.j)
        if key in closed:
            continue
        closed.add(key)
        explored.append(grid.index_to_xy(node.i, node.j))

        if key == (gi, gj):
            path = _reconstruct(came_from, key, grid)
            return GridSearchResult(path, np.asarray(explored, dtype=float), True, node.g)

        for ni, nj, step_cost in grid.neighbors8(node.i, node.j):
            nkey = (ni, nj)
            if nkey in closed:
                continue
            tentative = node.g + step_cost
            if tentative >= g_score.get(nkey, float("inf")):
                continue
            g_score[nkey] = tentative
            came_from[nkey] = key
            h = _heuristic(ni, nj, gi, gj, grid.resolution) if use_heuristic else 0.0
            heapq.heappush(open_heap, _Node(ni, nj, tentative, tentative + h))

    return GridSearchResult(np.zeros((0, 2)), np.asarray(explored, dtype=float), False, float("inf"))
