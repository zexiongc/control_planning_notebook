#!/usr/bin/env python3
"""Unified MuJoCo planning demo — live explore in the simulator, green = final path.

Usage
-----
  python tutorials/planning.py              # menu
  python tutorials/planning.py astar        # MuJoCo viewer
  python tutorials/planning.py rrt
  python tutorials/planning.py arm --headless

Methods: bfs, dijkstra, astar, rrt, rrt_connect, arm

In the MuJoCo window
--------------------
  light-blue / orange markers or capsules = explored search / trees
  green capsules                           = final chosen path
  blue robot body                          = current sample / playback
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import mujoco
import numpy as np

from control_planning.planners.grid_search import (
    astar,
    bfs,
    dijkstra,
    make_demo_map,
    manhattan,
)
from control_planning.planners.rrt import RRT, RRTConnect
from control_planning.systems.mujoco_sim import MujocoSim
from control_planning.utils.paths import SIMPLE_MODELS_DIR, ensure_repo_on_path
from control_planning.utils.seed import set_seed
from control_planning.viz.mujoco_viz import (
    add_capsule,
    add_sphere,
    clear_user_scn,
    ensure_mjpython,
)

ensure_repo_on_path()
FIG_DIR = REPO / "docs" / "images"
FIG_DIR.mkdir(parents=True, exist_ok=True)

METHODS = ("bfs", "dijkstra", "astar", "rrt", "rrt_connect", "arm")

EXPLORED = (0.55, 0.75, 1.0, 0.55)
TREE_A = (0.45, 0.7, 1.0, 0.7)
TREE_B = (1.0, 0.6, 0.3, 0.7)
PATH = (0.15, 0.85, 0.25, 1.0)
OBS = (0.25, 0.25, 0.25, 0.9)


OBSTACLES = [
    (3.5, 2.5, 4.5, 7.5),
    (4.0, 2.0, 7.5, 3.0),
    (1.5, 6.5, 4.5, 7.5),
    (6.5, 5.0, 7.5, 9.0),
]


def _xy(z: float = 0.05):
    def lift(p):
        p = np.asarray(p, dtype=float)
        return np.array([p[0], p[1], z])

    return lift


def _hold_viewer(viewer, seconds: float = 2.0) -> None:
    t0 = time.time()
    while viewer.is_running() and (time.time() - t0) < seconds:
        viewer.sync()
        time.sleep(0.02)


def _save_topdown(path_xy, explored_xy, obstacles, out_name: str, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6))
    for xmin, ymin, xmax, ymax in obstacles:
        ax.add_patch(
            plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, color="0.35", alpha=0.85)
        )
    if explored_xy:
        e = np.asarray(explored_xy)
        ax.scatter(e[:, 0], e[:, 1], s=8, c="#9ec9ff", label="explored")
    if path_xy is not None and len(path_xy):
        p = np.asarray(path_xy)
        ax.plot(p[:, 0], p[:, 1], "-o", color="tab:green", lw=2.5, ms=3, label="final path")
        ax.plot(p[0, 0], p[0, 1], "o", color="tab:blue", ms=8)
        ax.plot(p[-1, 0], p[-1, 1], "o", color="tab:red", ms=8)
    ax.set_aspect("equal")
    ax.legend(loc="best")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    out = FIG_DIR / out_name
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def run_grid(method: str, headless: bool) -> None:
    grid = make_demo_map(with_high_cost=True)
    start, goal = (2, 2), (17, 17)
    sim = MujocoSim(SIMPLE_MODELS_DIR / "plane_point.xml")
    model, data = sim.model, sim.data
    lift = _xy(0.08)
    explored = []

    # Build static obstacle AABB list from grid for user_scn + matplotlib
    obstacles = []
    for r in range(grid.nrows):
        for c in range(grid.ncols):
            if np.isinf(grid.cost[r, c]):
                xy = grid.to_world((r, c))
                half = 0.5 * grid.resolution
                obstacles.append((xy[0] - half, xy[1] - half, xy[0] + half, xy[1] + half))

    def draw_scene(viewer, path=None):
        clear_user_scn(viewer)
        for xmin, ymin, xmax, ymax in obstacles:
            # approximate each cell as a sphere at center (cheap); path uses capsules
            cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
            add_sphere(viewer, np.array([cx, cy, 0.12]), 0.18, OBS)
        for xy in explored[:: max(1, len(explored) // 200)]:
            add_sphere(viewer, lift(xy), 0.06, EXPLORED)
        if path is not None and len(path) > 1:
            for a, b in zip(path[:-1], path[1:]):
                add_capsule(viewer, lift(a), lift(b), 0.04, PATH)

    def on_expand(cell, visited):
        explored.append(grid.to_world(cell))

    planners = {
        "bfs": lambda: bfs(grid, start, goal, on_expand=on_expand),
        "dijkstra": lambda: dijkstra(grid, start, goal, on_expand=on_expand),
        "astar": lambda: astar(grid, start, goal, heuristic=manhattan, on_expand=on_expand),
    }

    if headless:
        res = planners[method]()
        path = np.array([grid.to_world(c) for c in res.path])
        _save_topdown(path, explored, obstacles, f"live_planning_{method}.png", f"MuJoCo/{method}")
        print(f"{method}: cost={res.cost:.2f} visited={len(res.visited)}")
        return

    from mujoco import viewer as mj_viewer

    print(f"MuJoCo planning [{method}] — explored = blue spheres, path = green")
    with mj_viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [5.0, 5.0, 0.0]
        viewer.cam.distance = 14.0
        viewer.cam.elevation = -50
        # Live expand: interleave search with redraws via callback
        last_draw = [0]

        def on_expand_live(cell, visited):
            explored.append(grid.to_world(cell))
            data.qpos[:] = explored[-1]
            mujoco.mj_forward(model, data)
            if len(explored) - last_draw[0] >= 3:
                with viewer.lock():
                    draw_scene(viewer)
                viewer.sync()
                last_draw[0] = len(explored)
                time.sleep(0.002)

        if method == "bfs":
            res = bfs(grid, start, goal, on_expand=on_expand_live)
        elif method == "dijkstra":
            res = dijkstra(grid, start, goal, on_expand=on_expand_live)
        else:
            res = astar(grid, start, goal, heuristic=manhattan, on_expand=on_expand_live)

        assert res.path
        path = np.array([grid.to_world(c) for c in res.path])
        # Animate final path along the robot
        with viewer.lock():
            draw_scene(viewer, path=path)
        for xy in path:
            if not viewer.is_running():
                break
            data.qpos[:] = xy
            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(0.05)
        _hold_viewer(viewer, 2.5)
        _save_topdown(path, explored, obstacles, f"live_planning_{method}.png", f"MuJoCo/{method}")
        print(f"{method}: cost={res.cost:.2f} visited={len(res.visited)}")


def _point_collision(q, radius=0.15):
    x, y = q
    if not (0.0 <= x <= 10.0 and 0.0 <= y <= 10.0):
        return True
    for xmin, ymin, xmax, ymax in OBSTACLES:
        if xmin - radius <= x <= xmax + radius and ymin - radius <= y <= ymax + radius:
            return True
    return False


def _seg_collision(a, b, checks=20):
    for s in np.linspace(0.0, 1.0, checks):
        if _point_collision(a + s * (b - a)):
            return True
    return False


def run_rrt(method: str, headless: bool) -> None:
    start, goal = np.array([1.0, 1.0]), np.array([9.0, 9.0])
    sim = MujocoSim(SIMPLE_MODELS_DIR / "plane_point.xml")
    model, data = sim.model, sim.data
    lift = _xy(0.08)
    edges_a, edges_b = [], []

    def draw_scene(viewer, path=None):
        clear_user_scn(viewer)
        for xmin, ymin, xmax, ymax in OBSTACLES:
            # box corners as spheres outline (simple)
            cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
            rx, ry = 0.5 * (xmax - xmin), 0.5 * (ymax - ymin)
            # use a flat box geom via sphere approximation at center with larger radius
            add_sphere(viewer, np.array([cx, cy, 0.2]), max(rx, ry) * 0.9, OBS)
        for a, b in edges_a:
            add_capsule(viewer, lift(a), lift(b), 0.02, TREE_A)
        for a, b in edges_b:
            add_capsule(viewer, lift(a), lift(b), 0.02, TREE_B)
        if path is not None and len(path) > 1:
            for a, b in zip(path[:-1], path[1:]):
                add_capsule(viewer, lift(a), lift(b), 0.045, PATH)

    low, high = np.array([0.0, 0.0]), np.array([10.0, 10.0])

    if headless:
        def on_expand(q_near, q_new, tree_id):
            (edges_a if tree_id == "a" else edges_b).append((q_near.copy(), q_new.copy()))

        cls = RRT if method == "rrt" else RRTConnect
        kwargs = dict(
            low=low,
            high=high,
            collision=_point_collision,
            segment_collision=_seg_collision,
            step_size=0.4,
            max_iter=4000,
            seed=0,
            on_expand=on_expand,
        )
        if method == "rrt":
            kwargs.update(goal_bias=0.1, goal_tol=0.35)
        res = cls(**kwargs).plan(start, goal)
        assert res.success
        explored = [e[1] for e in edges_a + edges_b]
        _save_topdown(res.path, explored, OBSTACLES, f"live_planning_{method}.png", f"MuJoCo/{method}")
        print(f"{method}: iters={res.iterations} path_pts={len(res.path)}")
        return

    from mujoco import viewer as mj_viewer

    print(f"MuJoCo planning [{method}] — tree A blue, tree B orange, path green")
    with mj_viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [5.0, 5.0, 0.0]
        viewer.cam.distance = 14.0
        viewer.cam.elevation = -50
        n = [0]

        def on_expand(q_near, q_new, tree_id):
            (edges_a if tree_id == "a" else edges_b).append((q_near.copy(), q_new.copy()))
            data.qpos[:] = q_new
            mujoco.mj_forward(model, data)
            n[0] += 1
            if n[0] % 4 == 0:
                with viewer.lock():
                    draw_scene(viewer)
                viewer.sync()
                time.sleep(0.001)

        cls = RRT if method == "rrt" else RRTConnect
        kwargs = dict(
            low=low,
            high=high,
            collision=_point_collision,
            segment_collision=_seg_collision,
            step_size=0.4,
            max_iter=4000,
            seed=0,
            on_expand=on_expand,
        )
        if method == "rrt":
            kwargs.update(goal_bias=0.1, goal_tol=0.35)
        res = cls(**kwargs).plan(start, goal)
        assert res.success
        with viewer.lock():
            draw_scene(viewer, path=res.path)
        for q in res.path:
            if not viewer.is_running():
                break
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(0.04)
        _hold_viewer(viewer, 2.5)
        explored = [e[1] for e in edges_a + edges_b]
        _save_topdown(res.path, explored, OBSTACLES, f"live_planning_{method}.png", f"MuJoCo/{method}")
        print(f"{method}: iters={res.iterations} path_pts={len(res.path)}")


def run_arm(headless: bool) -> None:
    sim = MujocoSim(SIMPLE_MODELS_DIR / "planar_arm_2dof.xml")
    model, data = sim.model, sim.data
    oid = model.geom("obstacle").id
    edges_a, edges_b = [], []

    def collision(q):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        mujoco.mj_collision(model, data)
        for i in range(data.ncon):
            c = data.contact[i]
            if oid in (c.geom1, c.geom2):
                return True
        return False

    def seg(a, b, checks=12):
        for s in np.linspace(0, 1, checks):
            if collision(a + s * (b - a)):
                return True
        return False

    def fk(q):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee")
        return data.site_xpos[sid].copy()

    start, goal = np.array([0.6, -0.8]), np.array([2.2, 0.6])

    def draw_scene(viewer, path=None):
        clear_user_scn(viewer)
        # EE-space explored edges
        for a, b in edges_a[-400:]:
            add_capsule(viewer, fk(a), fk(b), 0.008, TREE_A)
        for a, b in edges_b[-400:]:
            add_capsule(viewer, fk(a), fk(b), 0.008, TREE_B)
        if path is not None and len(path) > 1:
            ee = [fk(q) for q in path]
            for a, b in zip(ee[:-1], ee[1:]):
                add_capsule(viewer, a, b, 0.015, PATH)

    if headless:
        def on_expand(q_near, q_new, tree_id):
            (edges_a if tree_id == "a" else edges_b).append((q_near.copy(), q_new.copy()))

        res = RRTConnect(
            low=np.array([-2.5, -2.5]),
            high=np.array([2.5, 2.5]),
            collision=collision,
            segment_collision=seg,
            step_size=0.2,
            max_iter=5000,
            seed=1,
            on_expand=on_expand,
        ).plan(start, goal)
        assert res.success
        # densify playback for figure via FK path
        ee = np.array([fk(q)[:2] for q in res.path])
        _save_topdown(ee, [fk(b)[:2] for _, b in edges_a + edges_b],
                      [(0.37, -0.08, 0.53, 0.08)], "live_planning_arm.png", "MuJoCo arm RRT-Connect")
        print(f"arm: iters={res.iterations} path_pts={len(res.path)}")
        return

    from mujoco import viewer as mj_viewer

    print("MuJoCo arm planning — EE tree overlays; green = final workspace path")
    with mj_viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.3, 0.0, 0.2]
        viewer.cam.distance = 2.2
        n = [0]

        def on_expand(q_near, q_new, tree_id):
            (edges_a if tree_id == "a" else edges_b).append((q_near.copy(), q_new.copy()))
            data.qpos[:] = q_new
            mujoco.mj_forward(model, data)
            n[0] += 1
            if n[0] % 2 == 0:
                with viewer.lock():
                    draw_scene(viewer)
                viewer.sync()
                time.sleep(0.005)

        res = RRTConnect(
            low=np.array([-2.5, -2.5]),
            high=np.array([2.5, 2.5]),
            collision=collision,
            segment_collision=seg,
            step_size=0.2,
            max_iter=5000,
            seed=1,
            on_expand=on_expand,
        ).plan(start, goal)
        assert res.success
        with viewer.lock():
            draw_scene(viewer, path=res.path)
        for q in res.path:
            if not viewer.is_running():
                break
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(0.08)
        _hold_viewer(viewer, 3.0)
        ee = np.array([fk(q)[:2] for q in res.path])
        _save_topdown(ee, [fk(b)[:2] for _, b in edges_a + edges_b],
                      [(0.37, -0.08, 0.53, 0.08)], "live_planning_arm.png", "MuJoCo arm RRT-Connect")
        print(f"arm: iters={res.iterations} path_pts={len(res.path)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", nargs="?", choices=METHODS)
    parser.add_argument("--headless", action="store_true", help="no MuJoCo viewer")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        print("Available methods:")
        for m in METHODS:
            print(" ", m)
        return 0
    if args.method is None:
        print("Available methods:")
        for m in METHODS:
            print(" ", m)
        print("\nExample: python tutorials/planning.py astar")
        if not sys.stdin.isatty():
            return 0
        choice = input("Method> ").strip().lower()
        if choice not in METHODS:
            print("unknown method")
            return 1
        args.method = choice
    set_seed(0)
    if not args.headless:
        ensure_mjpython()  # macOS: re-exec under mjpython for the native viewer
    print(f"MuJoCo planning: {args.method}" + (" [headless]" if args.headless else " [viewer]"))
    if args.method in {"bfs", "dijkstra", "astar"}:
        run_grid(args.method, args.headless)
    elif args.method in {"rrt", "rrt_connect"}:
        run_rrt(args.method, args.headless)
    else:
        run_arm(args.headless)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
