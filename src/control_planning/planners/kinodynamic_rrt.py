"""Kinodynamic RRT for the planar hovercraft."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from control_planning.systems.hovercraft import Hovercraft

from .maze2d import Maze2D, trajectory_free


ProgressCb = Callable[[list[tuple[np.ndarray, np.ndarray]], np.ndarray | None], None]


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def state_distance(a: np.ndarray, b: np.ndarray, w: np.ndarray | None = None) -> float:
    """Weighted distance; angle wrapped."""
    if w is None:
        w = np.array([1.0, 1.0, 0.6, 0.25])
    d = np.asarray(a, dtype=float).ravel()[:4] - np.asarray(b, dtype=float).ravel()[:4]
    d[2] = _wrap(float(d[2]))
    return float(np.sqrt(np.sum((w * d) ** 2)))


@dataclass
class KinodynamicResult:
    path_states: np.ndarray  # (T, 4) dense trajectory including start
    path_controls: np.ndarray  # (T-1, 2)
    edges: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)  # tree segments (parent_xy, child_xy)
    success: bool = False
    n_nodes: int = 0


def kinodynamic_rrt(
    plant: Hovercraft,
    maze: Maze2D,
    *,
    max_iter: int = 6000,
    goal_bias: float = 0.12,
    seg_time: tuple[float, float] = (0.4, 1.2),
    goal_vel: float = 0.45,
    seed: int = 0,
    on_progress: ProgressCb | None = None,
    progress_every: int = 25,
) -> KinodynamicResult:
    """Grow a kinodynamic RRT until the hovercraft reaches the goal region."""
    rng = np.random.default_rng(seed)
    x0 = np.array([maze.start[0], maze.start[1], maze.start[2], 0.0], dtype=float)
    goal_xy = np.array(maze.goal, dtype=float)

    nodes = [x0.copy()]
    parent = [-1]
    ctrl_from_parent: list[np.ndarray | None] = [None]
    duration_from_parent: list[float] = [0.0]
    traj_from_parent: list[np.ndarray | None] = [None]
    edges: list[tuple[np.ndarray, np.ndarray]] = []

    def sample_state() -> np.ndarray:
        if rng.random() < goal_bias:
            # Goal-biased: near goal with random heading / low speed.
            return np.array(
                [
                    goal_xy[0] + rng.normal(0.0, 0.4),
                    goal_xy[1] + rng.normal(0.0, 0.4),
                    rng.uniform(-np.pi, np.pi),
                    rng.uniform(0.0, goal_vel),
                ]
            )
        return np.array(
            [
                rng.uniform(maze.xmin, maze.xmax),
                rng.uniform(maze.ymin, maze.ymax),
                rng.uniform(-np.pi, np.pi),
                rng.uniform(plant.v_min, plant.v_max),
            ]
        )

    def sample_control() -> np.ndarray:
        return np.array(
            [
                rng.uniform(plant.a_min, plant.a_max),
                rng.uniform(-plant.w_max, plant.w_max),
            ]
        )

    def nearest(q: np.ndarray) -> int:
        return int(np.argmin([state_distance(n, q) for n in nodes]))

    def reached_goal(s: np.ndarray) -> bool:
        return float(np.hypot(s[0] - goal_xy[0], s[1] - goal_xy[1])) <= maze.goal_radius and abs(s[3]) <= goal_vel

    for it in range(max_iter):
        q_rand = sample_state()
        idx = nearest(q_rand)
        # Try several random controls from nearest (expand).
        best = None
        for _ in range(4):
            u = sample_control()
            T = float(rng.uniform(*seg_time))
            xs, us = plant.propagate(nodes[idx], u, T)
            if not trajectory_free(xs, maze, plant.radius):
                continue
            # Prefer extensions that approach q_rand.
            score = state_distance(xs[-1], q_rand)
            if best is None or score < best[0]:
                best = (score, xs, us, u, T)
        if best is None:
            continue

        _, xs, us, u, T = best
        nodes.append(xs[-1].copy())
        parent.append(idx)
        ctrl_from_parent.append(u.copy())
        duration_from_parent.append(T)
        traj_from_parent.append(xs.copy())
        edges.append((nodes[idx][:2].copy(), xs[-1][:2].copy()))

        if on_progress is not None and (len(edges) % progress_every == 0):
            on_progress(edges, None)

        if any(reached_goal(s) for s in xs):
            # Pick first state on this segment that hits the goal.
            hit = len(xs) - 1
            for k, s in enumerate(xs):
                if reached_goal(s):
                    hit = k
                    break
            # Rebuild dense path.
            chain_idx = [len(nodes) - 1]
            while parent[chain_idx[-1]] >= 0:
                chain_idx.append(parent[chain_idx[-1]])
            chain_idx.reverse()

            pieces = [nodes[0].reshape(1, 4)]
            controls: list[np.ndarray] = []
            for nidx in chain_idx[1:]:
                traj = traj_from_parent[nidx]
                assert traj is not None
                if nidx == chain_idx[-1]:
                    traj = traj[: hit + 1]
                # drop duplicate junction
                pieces.append(traj[1:])
                n_seg = len(traj) - 1
                u_seg = ctrl_from_parent[nidx]
                assert u_seg is not None
                controls.extend([u_seg] * n_seg)

            path = np.vstack(pieces)
            if on_progress is not None:
                on_progress(edges, path[:, :2])
            return KinodynamicResult(
                path_states=path,
                path_controls=np.asarray(controls, dtype=float).reshape(-1, 2),
                edges=edges,
                success=True,
                n_nodes=len(nodes),
            )

    if on_progress is not None:
        on_progress(edges, None)
    return KinodynamicResult(
        path_states=np.zeros((0, 4)),
        path_controls=np.zeros((0, 2)),
        edges=edges,
        success=False,
        n_nodes=len(nodes),
    )
