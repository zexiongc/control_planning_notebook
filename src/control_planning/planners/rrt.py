"""Sampling-based planners: RRT and RRT-Connect in 2-D."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .grid_map import GridMap


Edge = tuple[np.ndarray, np.ndarray]  # (parent_xy, child_xy)
ProgressCb = Callable[[list[Edge], list[Edge] | None, np.ndarray | None], None]


@dataclass
class PlanResult:
    path: np.ndarray  # (N, 2)
    edges_a: list[Edge] = field(default_factory=list)
    edges_b: list[Edge] = field(default_factory=list)
    success: bool = False


def _nearest(nodes: list[np.ndarray], q: np.ndarray) -> int:
    d = [float(np.linalg.norm(n - q)) for n in nodes]
    return int(np.argmin(d))


def _steer(q_from: np.ndarray, q_to: np.ndarray, step: float) -> np.ndarray:
    v = q_to - q_from
    dist = float(np.linalg.norm(v))
    if dist <= step:
        return q_to.copy()
    return q_from + (step / dist) * v


def rrt(
    world: GridMap,
    start: np.ndarray,
    goal: np.ndarray,
    *,
    step: float = 0.25,
    goal_bias: float = 0.08,
    max_iter: int = 2500,
    goal_tol: float = 0.30,
    seed: int = 0,
    on_progress: ProgressCb | None = None,
    progress_every: int = 15,
) -> PlanResult:
    """Single-tree RRT from ``start`` toward ``goal``."""
    rng = np.random.default_rng(seed)
    start = np.asarray(start, dtype=float).ravel()[:2].copy()
    goal = np.asarray(goal, dtype=float).ravel()[:2].copy()
    nodes = [start]
    parent = [-1]
    edges: list[Edge] = []

    for it in range(max_iter):
        if rng.random() < goal_bias:
            q_rand = goal.copy()
        else:
            q_rand = np.array(
                [
                    rng.uniform(world.xmin, world.xmax),
                    rng.uniform(world.ymin, world.ymax),
                ]
            )
        idx = _nearest(nodes, q_rand)
        q_new = _steer(nodes[idx], q_rand, step)
        if not world.segment_free(nodes[idx], q_new):
            continue
        nodes.append(q_new)
        parent.append(idx)
        edges.append((nodes[idx].copy(), q_new.copy()))

        if on_progress is not None and (len(edges) % progress_every == 0 or it == max_iter - 1):
            on_progress(edges, None, None)

        if float(np.linalg.norm(q_new - goal)) <= goal_tol and world.segment_free(q_new, goal):
            # Connect to goal explicitly.
            nodes.append(goal.copy())
            parent.append(len(nodes) - 2)
            edges.append((q_new.copy(), goal.copy()))
            path = _trace(nodes, parent, len(nodes) - 1)
            if on_progress is not None:
                on_progress(edges, None, path)
            return PlanResult(path=path, edges_a=edges, success=True)

    if on_progress is not None:
        on_progress(edges, None, None)
    return PlanResult(path=np.zeros((0, 2)), edges_a=edges, success=False)


def rrt_connect(
    world: GridMap,
    start: np.ndarray,
    goal: np.ndarray,
    *,
    step: float = 0.25,
    max_iter: int = 2500,
    seed: int = 0,
    on_progress: ProgressCb | None = None,
    progress_every: int = 10,
) -> PlanResult:
    """Bidirectional RRT-Connect (Kuffner & LaValle)."""
    rng = np.random.default_rng(seed)
    start = np.asarray(start, dtype=float).ravel()[:2].copy()
    goal = np.asarray(goal, dtype=float).ravel()[:2].copy()

    nodes_a = [start]
    parent_a = [-1]
    edges_a: list[Edge] = []
    nodes_b = [goal]
    parent_b = [-1]
    edges_b: list[Edge] = []

    def extend(nodes: list[np.ndarray], parents: list[int], edges: list[Edge], q_target: np.ndarray) -> str:
        idx = _nearest(nodes, q_target)
        q_new = _steer(nodes[idx], q_target, step)
        if not world.segment_free(nodes[idx], q_new):
            return "Trapped"
        nodes.append(q_new)
        parents.append(idx)
        edges.append((nodes[idx].copy(), q_new.copy()))
        if float(np.linalg.norm(q_new - q_target)) < 1e-9:
            return "Reached"
        return "Advanced"

    def connect(nodes: list[np.ndarray], parents: list[int], edges: list[Edge], q_target: np.ndarray) -> str:
        status = "Advanced"
        while status == "Advanced":
            status = extend(nodes, parents, edges, q_target)
        return status

    tree_a = (nodes_a, parent_a, edges_a)
    tree_b = (nodes_b, parent_b, edges_b)

    for it in range(max_iter):
        q_rand = np.array(
            [rng.uniform(world.xmin, world.xmax), rng.uniform(world.ymin, world.ymax)]
        )
        na, pa, ea = tree_a
        if extend(na, pa, ea, q_rand) == "Trapped":
            tree_a, tree_b = tree_b, tree_a
            continue
        q_new = na[-1]
        nb, pb, eb = tree_b
        if connect(nb, pb, eb, q_new) == "Reached":
            # Trees meet at q_new (in A) and last node of B equals q_new.
            path_a = _trace(na, pa, len(na) - 1)
            path_b = _trace(nb, pb, len(nb) - 1)
            # path_b goes from goal-tree root (goal) to meeting point; reverse after drop duplicate.
            path = np.vstack([path_a, path_b[-2::-1]])
            # Ensure start→goal orientation when trees swapped.
            if float(np.linalg.norm(path[0] - start)) > float(np.linalg.norm(path[0] - goal)):
                path = path[::-1]
            if on_progress is not None:
                on_progress(edges_a, edges_b, path)
            return PlanResult(path=path, edges_a=edges_a, edges_b=edges_b, success=True)

        if on_progress is not None and (it % progress_every == 0):
            on_progress(edges_a, edges_b, None)

        tree_a, tree_b = tree_b, tree_a

    if on_progress is not None:
        on_progress(edges_a, edges_b, None)
    return PlanResult(path=np.zeros((0, 2)), edges_a=edges_a, edges_b=edges_b, success=False)


def _trace(nodes: list[np.ndarray], parent: list[int], idx: int) -> np.ndarray:
    chain = [nodes[idx]]
    while parent[idx] >= 0:
        idx = parent[idx]
        chain.append(nodes[idx])
    chain.reverse()
    return np.asarray(chain, dtype=float)


def _near_indices(nodes: list[np.ndarray], q: np.ndarray, radius: float) -> list[int]:
    return [i for i, n in enumerate(nodes) if float(np.linalg.norm(n - q)) <= radius]


def rrt_star(
    world: GridMap,
    start: np.ndarray,
    goal: np.ndarray,
    *,
    step: float = 0.25,
    goal_bias: float = 0.08,
    max_iter: int = 4000,
    goal_tol: float = 0.30,
    gamma: float = 1.8,
    seed: int = 0,
    on_progress: ProgressCb | None = None,
    progress_every: int = 20,
) -> PlanResult:
    """RRT* with parent choice + rewiring (Karaman & Frazzoli).

    Runs for ``max_iter`` iterations and returns the best collision-free path
    found into the goal ball (empty if never reached).
    """
    rng = np.random.default_rng(seed)
    start = np.asarray(start, dtype=float).ravel()[:2].copy()
    goal = np.asarray(goal, dtype=float).ravel()[:2].copy()
    nodes = [start]
    parent = [-1]
    cost = [0.0]

    best_parent: int | None = None
    best_goal_cost = float("inf")

    def rebuild_edges() -> list[Edge]:
        return [(nodes[p].copy(), nodes[i].copy()) for i, p in enumerate(parent) if p >= 0]

    def current_path() -> np.ndarray | None:
        if best_parent is None:
            return None
        return np.vstack([_trace(nodes, parent, best_parent), goal.reshape(1, 2)])

    def try_goal(i_new: int) -> None:
        nonlocal best_parent, best_goal_cost
        if float(np.linalg.norm(nodes[i_new] - goal)) > goal_tol:
            return
        if not world.segment_free(nodes[i_new], goal):
            return
        c = cost[i_new] + float(np.linalg.norm(nodes[i_new] - goal))
        if c + 1e-9 < best_goal_cost:
            best_parent = i_new
            best_goal_cost = c

    for it in range(1, max_iter + 1):
        if rng.random() < goal_bias:
            q_rand = goal.copy()
        else:
            q_rand = np.array(
                [rng.uniform(world.xmin, world.xmax), rng.uniform(world.ymin, world.ymax)]
            )

        idx = _nearest(nodes, q_rand)
        q_new = _steer(nodes[idx], q_rand, step)
        if not world.segment_free(nodes[idx], q_new):
            continue

        n = max(2, len(nodes))
        radius = min(step * 2.5, gamma * np.sqrt(np.log(n) / n))
        near = _near_indices(nodes, q_new, radius)
        if idx not in near:
            near.append(idx)

        best_p = idx
        best_c = cost[idx] + float(np.linalg.norm(nodes[idx] - q_new))
        for j in near:
            if not world.segment_free(nodes[j], q_new):
                continue
            c = cost[j] + float(np.linalg.norm(nodes[j] - q_new))
            if c < best_c:
                best_c = c
                best_p = j

        nodes.append(q_new)
        parent.append(best_p)
        cost.append(best_c)
        i_new = len(nodes) - 1

        for j in near:
            if j == best_p:
                continue
            c_via = cost[i_new] + float(np.linalg.norm(q_new - nodes[j]))
            if c_via + 1e-9 >= cost[j]:
                continue
            if not world.segment_free(q_new, nodes[j]):
                continue
            parent[j] = i_new
            cost[j] = c_via
            # After rewiring j, costs of descendants are stale; acceptable for a
            # teaching demo (full cascade is O(n) per rewire).

        try_goal(i_new)

        if on_progress is not None and (it % progress_every == 0 or it == max_iter):
            on_progress(rebuild_edges(), None, current_path())

    edges = rebuild_edges()
    path = current_path()
    if path is None:
        if on_progress is not None:
            on_progress(edges, None, None)
        return PlanResult(path=np.zeros((0, 2)), edges_a=edges, success=False)
    if on_progress is not None:
        on_progress(edges, None, path)
    return PlanResult(path=path, edges_a=edges, success=True)
