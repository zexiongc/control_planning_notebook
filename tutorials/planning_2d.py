#!/usr/bin/env python3
"""2-D motion planning demos (Matplotlib): Dijkstra, A*, RRT, RRT*, RRT-Connect.

Usage
-----
  python tutorials/planning_2d.py dijkstra
  python tutorials/planning_2d.py astar
  python tutorials/planning_2d.py rrt
  python tutorials/planning_2d.py rrt_star
  python tutorials/planning_2d.py rrt_connect
  python tutorials/planning_2d.py compare
  python tutorials/planning_2d.py compare --headless
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np

from control_planning.planners import (
    GridMap,
    RectObstacle,
    astar,
    dijkstra,
    rrt,
    rrt_connect,
    rrt_star,
)
from control_planning.utils.paths import ensure_repo_on_path
from control_planning.utils.seed import set_seed

ensure_repo_on_path()
FIG_DIR = REPO / "docs" / "images"
FIG_DIR.mkdir(parents=True, exist_ok=True)

METHODS = ("dijkstra", "astar", "rrt", "rrt_star", "rrt_connect", "compare")

# Shared scene.
XMIN, XMAX = 0.0, 10.0
YMIN, YMAX = 0.0, 8.0
RESOLUTION = 0.20
START = np.array([0.8, 0.8])
GOAL = np.array([9.2, 7.2])
OBSTACLES = (
    RectObstacle(2.2, 3.6, 0.0, 5.2),
    RectObstacle(5.0, 6.4, 2.5, 8.0),
    RectObstacle(7.0, 8.2, 0.0, 4.0),
)

COLORS = {
    "obstacle": "#2b2b2b",
    "explored": "#7eb6e8",
    "tree_a": "#5b9bd5",
    "tree_b": "#e07a3d",
    "path": "#2e8b57",
    "start": "#1b7837",
    "goal": "#c44536",
}


def make_world() -> GridMap:
    return GridMap(XMIN, XMAX, YMIN, YMAX, RESOLUTION, OBSTACLES)


def _setup_matplotlib(headless: bool):
    import matplotlib

    if headless:
        matplotlib.use("Agg", force=True)
    else:
        chosen = None
        for backend in ("MacOSX", "QtAgg", "Qt5Agg", "TkAgg"):
            try:
                matplotlib.use(backend, force=True)
                chosen = backend
                break
            except Exception:
                continue
        if chosen is None:
            matplotlib.use("Agg", force=True)
            print("No GUI matplotlib backend found; falling back to Agg.")
        else:
            print(f"Matplotlib backend: {chosen}")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    return plt, Rectangle


def _draw_world(ax, Rectangle) -> None:
    ax.set_xlim(XMIN - 0.2, XMAX + 0.2)
    ax.set_ylim(YMIN - 0.2, YMAX + 0.2)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True, alpha=0.25)
    for obs in OBSTACLES:
        ax.add_patch(
            Rectangle(
                (obs.xmin, obs.ymin),
                obs.xmax - obs.xmin,
                obs.ymax - obs.ymin,
                facecolor=COLORS["obstacle"],
                edgecolor="0.15",
                lw=1.0,
                zorder=2,
            )
        )
    ax.plot(START[0], START[1], "o", color=COLORS["start"], ms=10, zorder=6, label="start")
    ax.plot(GOAL[0], GOAL[1], "*", color=COLORS["goal"], ms=14, zorder=6, label="goal")


def run_grid(method: str, headless: bool) -> None:
    plt, Rectangle = _setup_matplotlib(headless)
    world = make_world()
    solver = dijkstra if method == "dijkstra" else astar
    result = solver(world, tuple(START), tuple(GOAL))
    title = "Dijkstra" if method == "dijkstra" else "A*"

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    fig.suptitle(f"2-D planning — {title}")
    _draw_world(ax, Rectangle)
    (explored_sc,) = ax.plot([], [], ".", color=COLORS["explored"], ms=3.5, alpha=0.75, zorder=3, label="explored")
    (path_ln,) = ax.plot([], [], "-", color=COLORS["path"], lw=2.8, zorder=5, label="path")
    status = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=10, family="monospace")
    ax.legend(loc="upper right", framealpha=0.9)

    if not headless:
        plt.ion()
        fig.show()
        fig.canvas.draw()
        fig.canvas.flush_events()

    explored = result.explored_xy
    n = len(explored)
    chunk = max(1, n // 80)

    def redraw(k: int, show_path: bool) -> None:
        pts = explored[:k]
        if len(pts):
            explored_sc.set_data(pts[:, 0], pts[:, 1])
        if show_path and result.success:
            path_ln.set_data(result.path_xy[:, 0], result.path_xy[:, 1])
        status.set_text(
            f"explored={k}/{n}   "
            + (f"cost={result.cost:.2f} m" if result.success and show_path else "searching…")
        )
        fig.canvas.draw_idle()
        if not headless:
            fig.canvas.flush_events()
            plt.pause(0.001)

    for k in range(0, n + 1, chunk):
        step_start = time.time()
        redraw(min(k, n), show_path=False)
        if not headless:
            elapsed = time.time() - step_start
            if elapsed < 0.02:
                time.sleep(0.02 - elapsed)
    redraw(n, show_path=True)

    out = FIG_DIR / f"planning_2d_{method}.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)
    print(f"{title}: success={result.success}  explored={n}  cost={result.cost:.3f}")

    if not headless:
        print("Close the figure window to finish.")
        plt.ioff()
        plt.show()
    else:
        plt.close(fig)


def run_rrt(method: str, headless: bool) -> None:
    plt, Rectangle = _setup_matplotlib(headless)
    world = make_world()
    titles = {"rrt": "RRT", "rrt_star": "RRT*", "rrt_connect": "RRT-Connect"}
    title = titles[method]
    bidirectional = method == "rrt_connect"

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    fig.suptitle(f"2-D planning — {title}")
    _draw_world(ax, Rectangle)
    tree_a_ln = ax.plot([], [], "-", color=COLORS["tree_a"], lw=0.9, alpha=0.85, zorder=3, label="tree A")[0]
    tree_b_ln = None
    if bidirectional:
        tree_b_ln = ax.plot([], [], "-", color=COLORS["tree_b"], lw=0.9, alpha=0.85, zorder=3, label="tree B")[0]
    (path_ln,) = ax.plot([], [], "-", color=COLORS["path"], lw=2.8, zorder=5, label="path")
    status = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=10, family="monospace")
    ax.legend(loc="upper right", framealpha=0.9)

    if not headless:
        plt.ion()
        fig.show()
        fig.canvas.draw()
        fig.canvas.flush_events()

    def edges_to_lines(edges):
        if not edges:
            return [], []
        xs, ys = [], []
        for a, b in edges:
            xs.extend([a[0], b[0], np.nan])
            ys.extend([a[1], b[1], np.nan])
        return xs, ys

    frames_hold: list[tuple] = []

    def on_progress(edges_a, edges_b, path):
        frames_hold.append(
            (
                list(edges_a),
                list(edges_b) if edges_b is not None else None,
                None if path is None else path.copy(),
            )
        )
        if not headless and len(frames_hold) % 2 == 0:
            _paint(frames_hold[-1])

    def _paint(frame) -> None:
        ea, eb, path = frame
        xs, ys = edges_to_lines(ea)
        tree_a_ln.set_data(xs, ys)
        if tree_b_ln is not None and eb is not None:
            xs2, ys2 = edges_to_lines(eb)
            tree_b_ln.set_data(xs2, ys2)
        if path is not None and len(path):
            path_ln.set_data(path[:, 0], path[:, 1])
        n_b = 0 if eb is None else len(eb)
        status.set_text(
            f"edges A={len(ea)}"
            + (f"  B={n_b}" if bidirectional else "")
            + ("  done" if path is not None else "")
        )
        fig.canvas.draw_idle()
        if not headless:
            fig.canvas.flush_events()
            plt.pause(0.001)

    if method == "rrt_connect":
        result = rrt_connect(
            world, START, GOAL, step=0.28, max_iter=3000, seed=0, on_progress=on_progress, progress_every=8
        )
    elif method == "rrt_star":
        result = rrt_star(
            world,
            START,
            GOAL,
            step=0.28,
            goal_bias=0.1,
            max_iter=3500,
            goal_tol=0.35,
            gamma=2.0,
            seed=0,
            on_progress=on_progress,
            progress_every=25,
        )
    else:
        result = rrt(
            world,
            START,
            GOAL,
            step=0.28,
            goal_bias=0.1,
            max_iter=4000,
            goal_tol=0.35,
            seed=0,
            on_progress=on_progress,
            progress_every=12,
        )

    if frames_hold:
        stride = max(1, len(frames_hold) // 60)
        for fr in frames_hold[::stride]:
            step_start = time.time()
            _paint(fr)
            if not headless:
                elapsed = time.time() - step_start
                if elapsed < 0.015:
                    time.sleep(0.015 - elapsed)
        _paint(frames_hold[-1])
    if result.success:
        path_ln.set_data(result.path[:, 0], result.path[:, 1])
        plen = float(np.sum(np.linalg.norm(np.diff(result.path, axis=0), axis=1)))
        status.set_text(
            f"edges A={len(result.edges_a)}"
            + (f"  B={len(result.edges_b)}" if bidirectional else "")
            + f"  path={plen:.2f} m"
        )
        fig.canvas.draw_idle()

    out = FIG_DIR / f"planning_2d_{method}.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)
    print(f"{title}: success={result.success}  path_len={len(result.path)}")

    if not headless:
        print("Close the figure window to finish.")
        plt.ioff()
        plt.show()
    else:
        plt.close(fig)


def run_compare(headless: bool) -> None:
    plt, Rectangle = _setup_matplotlib(headless)
    world = make_world()

    res_a = astar(world, tuple(START), tuple(GOAL))
    res_r = rrt(world, START, GOAL, step=0.28, goal_bias=0.1, max_iter=4000, goal_tol=0.35, seed=0)
    res_s = rrt_star(
        world, START, GOAL, step=0.28, goal_bias=0.1, max_iter=3500, goal_tol=0.35, gamma=2.0, seed=0
    )
    res_c = rrt_connect(world, START, GOAL, step=0.28, max_iter=3000, seed=0)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5), layout="constrained")
    fig.suptitle("2-D planning compare — A* · RRT · RRT* · RRT-Connect")
    panels = [
        (axes[0, 0], "A*", res_a.explored_xy, None, None, res_a.path_xy if res_a.success else None),
        (axes[0, 1], "RRT", None, res_r.edges_a, None, res_r.path if res_r.success else None),
        (axes[1, 0], "RRT*", None, res_s.edges_a, None, res_s.path if res_s.success else None),
        (axes[1, 1], "RRT-Connect", None, res_c.edges_a, res_c.edges_b, res_c.path if res_c.success else None),
    ]

    def edges_to_lines(edges):
        xs, ys = [], []
        for a, b in edges:
            xs.extend([a[0], b[0], np.nan])
            ys.extend([a[1], b[1], np.nan])
        return xs, ys

    def path_len(path):
        if path is None or len(path) < 2:
            return float("nan")
        return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))

    for ax, title, explored, ea, eb, path in panels:
        _draw_world(ax, Rectangle)
        ax.set_title(f"{title}" + (f"  ({path_len(path):.2f} m)" if path is not None else ""))
        if explored is not None and len(explored):
            ax.plot(explored[:, 0], explored[:, 1], ".", color=COLORS["explored"], ms=2.5, alpha=0.7, zorder=3)
        if ea:
            xs, ys = edges_to_lines(ea)
            ax.plot(xs, ys, "-", color=COLORS["tree_a"], lw=0.7, alpha=0.8, zorder=3)
        if eb:
            xs, ys = edges_to_lines(eb)
            ax.plot(xs, ys, "-", color=COLORS["tree_b"], lw=0.7, alpha=0.8, zorder=3)
        if path is not None and len(path):
            ax.plot(path[:, 0], path[:, 1], "-", color=COLORS["path"], lw=2.4, zorder=5)

    out = FIG_DIR / "planning_2d_compare.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)
    print(
        f"A*={path_len(res_a.path_xy if res_a.success else None):.2f}  "
        f"RRT={path_len(res_r.path if res_r.success else None):.2f}  "
        f"RRT*={path_len(res_s.path if res_s.success else None):.2f}  "
        f"RRT-Connect={path_len(res_c.path if res_c.success else None):.2f}"
    )
    if not headless:
        print("Close the figure window to finish.")
        plt.show()
    else:
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "method",
        nargs="?",
        choices=METHODS,
        help="dijkstra | astar | rrt | rrt_star | rrt_connect | compare",
    )
    parser.add_argument("--headless", action="store_true", help="no live window")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list or args.method is None:
        print("Available methods:")
        for m in METHODS:
            print(" ", m)
        print("\nExample: python tutorials/planning_2d.py rrt_star")
        if args.list or not sys.stdin.isatty():
            return 0
        choice = input("Method> ").strip().lower()
        if choice not in METHODS:
            print("unknown method")
            return 1
        args.method = choice

    set_seed(0)
    print(f"2-D planning: {args.method} [{'headless' if args.headless else 'live-plot'}]")
    if args.method == "compare":
        run_compare(args.headless)
    elif args.method in {"dijkstra", "astar"}:
        run_grid(args.method, args.headless)
    else:
        run_rrt(args.method, args.headless)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
