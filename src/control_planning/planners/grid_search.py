"""Grid path planning: BFS, Dijkstra, and A* on a shared 2-D occupancy map."""

from __future__ import annotations

from dataclasses import dataclass, field
from heapq import heappop, heappush
from typing import Callable, Iterable

import numpy as np


NeighborFn = Callable[[tuple[int, int]], Iterable[tuple[tuple[int, int], float]]]


@dataclass
class GridMap:
    """2-D grid. ``cost[r, c]`` is traversal cost; ``np.inf`` means obstacle.

    Cell centers map to world coordinates with origin at the lower-left corner
    of cell (0, 0): ``x = (c + 0.5) * resolution``, ``y = (r + 0.5) * resolution``.
    """

    cost: np.ndarray
    resolution: float = 1.0
    origin_xy: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        self.cost = np.asarray(self.cost, dtype=float)
        self.nrows, self.ncols = self.cost.shape

    def in_bounds(self, cell: tuple[int, int]) -> bool:
        r, c = cell
        return 0 <= r < self.nrows and 0 <= c < self.ncols

    def is_free(self, cell: tuple[int, int]) -> bool:
        return self.in_bounds(cell) and np.isfinite(self.cost[cell])

    def cell_cost(self, cell: tuple[int, int]) -> float:
        return float(self.cost[cell])

    def neighbors4(self, cell: tuple[int, int]) -> list[tuple[tuple[int, int], float]]:
        r, c = cell
        out = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (r + dr, c + dc)
            if self.is_free(nxt):
                # Edge cost = cost of entering the neighbor cell.
                out.append((nxt, self.cell_cost(nxt)))
        return out

    def neighbors8(self, cell: tuple[int, int]) -> list[tuple[tuple[int, int], float]]:
        r, c = cell
        out = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nxt = (r + dr, c + dc)
                if not self.is_free(nxt):
                    continue
                step = np.hypot(dr, dc)
                out.append((nxt, step * self.cell_cost(nxt)))
        return out

    def to_world(self, cell: tuple[int, int]) -> np.ndarray:
        r, c = cell
        x = self.origin_xy[0] + (c + 0.5) * self.resolution
        y = self.origin_xy[1] + (r + 0.5) * self.resolution
        return np.array([x, y])

    def to_cell(self, xy: np.ndarray) -> tuple[int, int]:
        c = int((xy[0] - self.origin_xy[0]) / self.resolution)
        r = int((xy[1] - self.origin_xy[1]) / self.resolution)
        return r, c


@dataclass
class SearchResult:
    path: list[tuple[int, int]]
    cost: float
    visited: set[tuple[int, int]] = field(default_factory=set)
    came_from: dict = field(default_factory=dict)


def _reconstruct(came_from: dict, goal: tuple[int, int]) -> list[tuple[int, int]]:
    node = goal
    path = [node]
    while node in came_from:
        node = came_from[node]
        path.append(node)
    path.reverse()
    return path


ExpandCb = Callable[[tuple[int, int], set[tuple[int, int]]], None]


def bfs(
    grid: GridMap,
    start: tuple[int, int],
    goal: tuple[int, int],
    neighbors: NeighborFn | None = None,
    on_expand: ExpandCb | None = None,
) -> SearchResult:
    """Breadth-first search. Treats every edge as unit cost (ignores map costs)."""
    neigh = neighbors or grid.neighbors4
    from collections import deque

    q = deque([start])
    came_from: dict = {}
    visited = {start}
    if on_expand is not None:
        on_expand(start, set(visited))
    while q:
        cur = q.popleft()
        if cur == goal:
            path = _reconstruct(came_from, goal)
            return SearchResult(path=path, cost=float(len(path) - 1), visited=visited, came_from=came_from)
        for nxt, _ in neigh(cur):
            if nxt not in visited:
                visited.add(nxt)
                came_from[nxt] = cur
                q.append(nxt)
                if on_expand is not None:
                    on_expand(nxt, set(visited))
    return SearchResult(path=[], cost=np.inf, visited=visited, came_from=came_from)


def dijkstra(
    grid: GridMap,
    start: tuple[int, int],
    goal: tuple[int, int],
    neighbors: NeighborFn | None = None,
    on_expand: ExpandCb | None = None,
) -> SearchResult:
    """Uniform-cost search using the map edge costs."""
    neigh = neighbors or grid.neighbors4
    open_heap: list[tuple[float, tuple[int, int]]] = [(0.0, start)]
    came_from: dict = {}
    cost_so_far = {start: 0.0}
    visited: set[tuple[int, int]] = set()
    while open_heap:
        cost, cur = heappop(open_heap)
        if cur in visited:
            continue
        visited.add(cur)
        if on_expand is not None:
            on_expand(cur, set(visited))
        if cur == goal:
            path = _reconstruct(came_from, goal)
            return SearchResult(path=path, cost=cost, visited=visited, came_from=came_from)
        for nxt, edge in neigh(cur):
            new_cost = cost + edge
            if new_cost < cost_so_far.get(nxt, np.inf):
                cost_so_far[nxt] = new_cost
                came_from[nxt] = cur
                heappush(open_heap, (new_cost, nxt))
    return SearchResult(path=[], cost=np.inf, visited=visited, came_from=came_from)


def manhattan(a: tuple[int, int], b: tuple[int, int]) -> float:
    return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))


def euclidean(a: tuple[int, int], b: tuple[int, int]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def astar(
    grid: GridMap,
    start: tuple[int, int],
    goal: tuple[int, int],
    neighbors: NeighborFn | None = None,
    heuristic: Callable[[tuple[int, int], tuple[int, int]], float] = manhattan,
    on_expand: ExpandCb | None = None,
) -> SearchResult:
    """A* with admissible heuristic (default: 4-connected Manhattan)."""
    neigh = neighbors or grid.neighbors4
    open_heap: list[tuple[float, float, tuple[int, int]]] = [(heuristic(start, goal), 0.0, start)]
    came_from: dict = {}
    g_score = {start: 0.0}
    visited: set[tuple[int, int]] = set()
    while open_heap:
        f, g, cur = heappop(open_heap)
        if cur in visited:
            continue
        visited.add(cur)
        if on_expand is not None:
            on_expand(cur, set(visited))
        if cur == goal:
            path = _reconstruct(came_from, goal)
            return SearchResult(path=path, cost=g, visited=visited, came_from=came_from)
        for nxt, edge in neigh(cur):
            tentative = g + edge
            if tentative < g_score.get(nxt, np.inf):
                g_score[nxt] = tentative
                came_from[nxt] = cur
                heappush(open_heap, (tentative + heuristic(nxt, goal), tentative, nxt))
    return SearchResult(path=[], cost=np.inf, visited=visited, came_from=came_from)


def make_demo_map(with_high_cost: bool = False) -> GridMap:
    """Shared 20×20 demo map for Chapter 03 (and reused later)."""
    cost = np.ones((20, 20), dtype=float)
    # Block obstacles
    cost[5:15, 8] = np.inf
    cost[5, 8:15] = np.inf
    cost[14, 3:9] = np.inf
    cost[10:18, 14] = np.inf
    if with_high_cost:
        # Expensive band that a greedy short path may avoid
        cost[2:18, 11:13] = 5.0
        cost[2:18, 11] = np.where(np.isinf(cost[2:18, 11]), np.inf, 5.0)
        cost[2:18, 12] = np.where(np.isinf(cost[2:18, 12]), np.inf, 5.0)
    return GridMap(cost=cost, resolution=0.5, origin_xy=(0.0, 0.0))
