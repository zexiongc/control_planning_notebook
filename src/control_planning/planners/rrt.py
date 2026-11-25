"""RRT and RRT-Connect for Euclidean configuration spaces."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


CollisionFn = Callable[[np.ndarray], bool]  # True if configuration is in collision
SegmentCollisionFn = Callable[[np.ndarray, np.ndarray], bool]  # True if segment collides


# on_expand(q_near, q_new, tree_id) where tree_id is "a" or "b"
RRTExpandCb = Callable[[np.ndarray, np.ndarray, str], None]


@dataclass
class PlanResult:
    path: np.ndarray  # (N, dim)
    success: bool
    iterations: int
    nodes_a: int = 0
    nodes_b: int = 0
    tree_a: list[np.ndarray] = field(default_factory=list)
    tree_b: list[np.ndarray] = field(default_factory=list)
    edges_a: list[tuple[int, int]] = field(default_factory=list)  # (parent, child)
    edges_b: list[tuple[int, int]] = field(default_factory=list)


class _Tree:
    def __init__(self, root: np.ndarray):
        self.nodes = [np.asarray(root, dtype=float).copy()]
        self.parent = [-1]

    def nearest(self, q: np.ndarray) -> int:
        dists = [np.linalg.norm(n - q) for n in self.nodes]
        return int(np.argmin(dists))

    def add(self, q: np.ndarray, parent_idx: int) -> int:
        self.nodes.append(np.asarray(q, dtype=float).copy())
        self.parent.append(parent_idx)
        return len(self.nodes) - 1

    def path_to_root(self, idx: int) -> list[np.ndarray]:
        path = []
        while idx >= 0:
            path.append(self.nodes[idx])
            idx = self.parent[idx]
        path.reverse()
        return path


def _steer(q_from: np.ndarray, q_to: np.ndarray, step: float) -> np.ndarray:
    d = q_to - q_from
    dist = np.linalg.norm(d)
    if dist <= step:
        return q_to.copy()
    return q_from + (step / dist) * d


def _segment_free(
    q_a: np.ndarray,
    q_b: np.ndarray,
    collision: CollisionFn,
    segment_collision: SegmentCollisionFn | None,
    checks: int = 10,
) -> bool:
    if segment_collision is not None:
        return not segment_collision(q_a, q_b)
    for s in np.linspace(0.0, 1.0, checks + 2)[1:-1]:
        if collision(q_a + s * (q_b - q_a)):
            return False
    return not collision(q_b)


@dataclass
class RRT:
    """Single-tree RRT in a box-bounded configuration space."""

    low: np.ndarray
    high: np.ndarray
    collision: CollisionFn
    step_size: float = 0.3
    goal_bias: float = 0.05
    max_iter: int = 2000
    goal_tol: float = 0.2
    seed: int = 0
    segment_collision: SegmentCollisionFn | None = None
    on_expand: RRTExpandCb | None = None

    def plan(self, start: np.ndarray, goal: np.ndarray) -> PlanResult:
        rng = np.random.default_rng(self.seed)
        start = np.asarray(start, dtype=float)
        goal = np.asarray(goal, dtype=float)
        if self.collision(start) or self.collision(goal):
            return PlanResult(path=np.zeros((0, start.size)), success=False, iterations=0)
        tree = _Tree(start)
        edges: list[tuple[int, int]] = []
        for it in range(1, self.max_iter + 1):
            if rng.random() < self.goal_bias:
                q_rand = goal.copy()
            else:
                q_rand = rng.uniform(self.low, self.high)
            idx_near = tree.nearest(q_rand)
            q_near = tree.nodes[idx_near]
            q_new = _steer(q_near, q_rand, self.step_size)
            if not _segment_free(q_near, q_new, self.collision, self.segment_collision):
                continue
            idx_new = tree.add(q_new, idx_near)
            edges.append((idx_near, idx_new))
            if self.on_expand is not None:
                self.on_expand(q_near, q_new, "a")
            if np.linalg.norm(q_new - goal) <= self.goal_tol:
                if _segment_free(q_new, goal, self.collision, self.segment_collision):
                    idx_goal = tree.add(goal, idx_new)
                    edges.append((idx_new, idx_goal))
                    if self.on_expand is not None:
                        self.on_expand(q_new, goal, "a")
                    path = np.asarray(tree.path_to_root(len(tree.nodes) - 1))
                    return PlanResult(
                        path=path,
                        success=True,
                        iterations=it,
                        nodes_a=len(tree.nodes),
                        tree_a=list(tree.nodes),
                        edges_a=edges,
                    )
        return PlanResult(
            path=np.zeros((0, start.size)),
            success=False,
            iterations=self.max_iter,
            nodes_a=len(tree.nodes),
            tree_a=list(tree.nodes),
            edges_a=edges,
        )


@dataclass
class RRTConnect:
    """Bidirectional RRT-Connect (Kuffner & LaValle)."""

    low: np.ndarray
    high: np.ndarray
    collision: CollisionFn
    step_size: float = 0.3
    max_iter: int = 2000
    seed: int = 0
    segment_collision: SegmentCollisionFn | None = None
    on_expand: RRTExpandCb | None = None

    def plan(self, start: np.ndarray, goal: np.ndarray) -> PlanResult:
        rng = np.random.default_rng(self.seed)
        start = np.asarray(start, dtype=float)
        goal = np.asarray(goal, dtype=float)
        if self.collision(start) or self.collision(goal):
            return PlanResult(path=np.zeros((0, start.size)), success=False, iterations=0)

        tree_a = _Tree(start)
        tree_b = _Tree(goal)
        edges_a: list[tuple[int, int]] = []
        edges_b: list[tuple[int, int]] = []
        # Which physical tree currently sits in tree_a / tree_b slots (swap flips labels).
        label_a, label_b = "a", "b"
        edge_map = {"a": edges_a, "b": edges_b}

        def extend(tree: _Tree, q_target: np.ndarray, label: str) -> tuple[str, int]:
            idx_near = tree.nearest(q_target)
            q_near = tree.nodes[idx_near]
            q_new = _steer(q_near, q_target, self.step_size)
            if not _segment_free(q_near, q_new, self.collision, self.segment_collision):
                return "trapped", -1
            idx_new = tree.add(q_new, idx_near)
            edge_map[label].append((idx_near, idx_new))
            if self.on_expand is not None:
                self.on_expand(q_near, q_new, label)
            if np.allclose(q_new, q_target):
                return "reached", idx_new
            return "advanced", idx_new

        def connect(tree: _Tree, q: np.ndarray, label: str) -> tuple[str, int]:
            status = "advanced"
            idx = -1
            while status == "advanced":
                status, idx = extend(tree, q, label)
            return status, idx

        for it in range(1, self.max_iter + 1):
            q_rand = rng.uniform(self.low, self.high)
            status_a, idx_a = extend(tree_a, q_rand, label_a)
            if status_a != "trapped":
                status_b, idx_b = connect(tree_b, tree_a.nodes[idx_a], label_b)
                if status_b == "reached":
                    path_a = tree_a.path_to_root(idx_a)
                    path_b = tree_b.path_to_root(idx_b)
                    path = path_a + list(reversed(path_b))[1:]
                    # Map trees back to start/goal sides for reporting.
                    if label_a == "a":
                        ta, tb, ea, eb = tree_a, tree_b, edges_a, edges_b
                    else:
                        ta, tb, ea, eb = tree_b, tree_a, edges_b, edges_a
                    return PlanResult(
                        path=np.asarray(path),
                        success=True,
                        iterations=it,
                        nodes_a=len(ta.nodes),
                        nodes_b=len(tb.nodes),
                        tree_a=list(ta.nodes),
                        tree_b=list(tb.nodes),
                        edges_a=ea,
                        edges_b=eb,
                    )
            tree_a, tree_b = tree_b, tree_a
            label_a, label_b = label_b, label_a

        if label_a == "a":
            ta, tb, ea, eb = tree_a, tree_b, edges_a, edges_b
        else:
            ta, tb, ea, eb = tree_b, tree_a, edges_b, edges_a
        return PlanResult(
            path=np.zeros((0, start.size)),
            success=False,
            iterations=self.max_iter,
            nodes_a=len(ta.nodes),
            nodes_b=len(tb.nodes),
            tree_a=list(ta.nodes),
            tree_b=list(tb.nodes),
            edges_a=ea,
            edges_b=eb,
        )
