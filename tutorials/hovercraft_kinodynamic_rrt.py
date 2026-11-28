#!/usr/bin/env python3
"""
Usage
-----
  python tutorials/hovercraft_kinodynamic_rrt.py
  python tutorials/hovercraft_kinodynamic_rrt.py --headless

Plan a dynamically feasible trajectory with kinodynamic RRT
(state ``[x,y,θ,v]``, controls ``[a,ω]``), then animate the tree growth
and hovercraft playback in Matplotlib.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np

from control_planning.planners.kinodynamic_rrt import kinodynamic_rrt
from control_planning.planners.maze2d import HOVERCRAFT_MAZE
from control_planning.systems.hovercraft import Hovercraft
from control_planning.utils.paths import ensure_repo_on_path
from control_planning.utils.seed import set_seed

ensure_repo_on_path()
FIG_DIR = REPO / "docs" / "images"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MAZE = HOVERCRAFT_MAZE


def _setup_matplotlib(headless: bool):
    import matplotlib

    if headless:
        matplotlib.use("Agg", force=True)
    else:
        for backend in ("MacOSX", "QtAgg", "Qt5Agg", "TkAgg"):
            try:
                matplotlib.use(backend, force=True)
                print(f"Matplotlib backend: {backend}")
                break
            except Exception:
                continue
        else:
            matplotlib.use("Agg", force=True)
            print("No GUI matplotlib backend; using Agg.")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

    return plt, Rectangle, Circle, Polygon, FancyArrowPatch


def _craft_polygon(x: float, y: float, theta: float, length: float = 0.70, width: float = 0.40) -> np.ndarray:
    hx, hy = 0.5 * length, 0.5 * width
    corners = np.array([[-hx, -hy], [hx * 0.55, -hy], [hx, 0.0], [hx * 0.55, hy], [-hx, hy]])
    c, s = np.cos(theta), np.sin(theta)
    return corners @ np.array([[c, -s], [s, c]]).T + np.array([x, y])


def _draw_maze(ax, Rectangle, Circle) -> None:
    ax.set_xlim(MAZE.xmin - 0.35, MAZE.xmax + 0.35)
    ax.set_ylim(MAZE.ymin - 0.35, MAZE.ymax + 0.35)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True, alpha=0.22)
    for w in MAZE.walls:
        ax.add_patch(
            Rectangle(
                (w.xmin, w.ymin),
                w.xmax - w.xmin,
                w.ymax - w.ymin,
                facecolor="#2b2f36",
                edgecolor="#111",
                lw=0.8,
                zorder=2,
            )
        )
    ax.add_patch(
        Circle(MAZE.goal, MAZE.goal_radius, facecolor="#2ecc71", alpha=0.28, zorder=1, label="goal")
    )
    ax.plot(MAZE.start[0], MAZE.start[1], "o", color="#1b7837", ms=9, zorder=5, label="start")
    ax.plot(MAZE.goal[0], MAZE.goal[1], "*", color="#c44536", ms=14, zorder=5)


def _edges_xy(edges) -> tuple[list[float], list[float]]:
    xs, ys = [], []
    for a, b in edges:
        xs.extend([a[0], b[0], np.nan])
        ys.extend([a[1], b[1], np.nan])
    return xs, ys


def plan(seed: int = 0):
    plant = Hovercraft(dt=0.05, radius=0.32)
    snapshots: list[tuple] = []

    def on_progress(edges, path_xy):
        snapshots.append((list(edges), None if path_xy is None else np.asarray(path_xy)))

    print("Planning kinodynamic RRT…")
    t0 = time.time()
    result = kinodynamic_rrt(
        plant,
        MAZE,
        max_iter=8000,
        goal_bias=0.15,
        seg_time=(0.35, 1.0),
        goal_vel=0.5,
        seed=seed,
        on_progress=on_progress,
        progress_every=12,
    )
    print(
        f"  done in {time.time() - t0:.2f}s  success={result.success}  "
        f"nodes={result.n_nodes}  path_T={len(result.path_states)}"
    )
    return result, snapshots


def animate(result, snapshots, headless: bool) -> None:
    plt, Rectangle, Circle, Polygon, _Arrow = _setup_matplotlib(headless)
    fig, ax = plt.subplots(figsize=(10.5, 7.4))
    fig.suptitle("Hovercraft kinodynamic RRT — maze")
    _draw_maze(ax, Rectangle, Circle)

    (tree_ln,) = ax.plot([], [], "-", color="#5b9bd5", lw=0.75, alpha=0.55, zorder=3, label="RRT tree")
    (path_ln,) = ax.plot([], [], "-", color="#2e8b57", lw=2.6, zorder=4, label="path")
    craft = Polygon(
        _craft_polygon(MAZE.start[0], MAZE.start[1], MAZE.start[2]),
        closed=True,
        facecolor="#3498db",
        edgecolor="#1a5276",
        lw=1.4,
        zorder=6,
        alpha=0.95,
        label="hovercraft",
    )
    ax.add_patch(craft)
    status = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=10, family="monospace")
    ax.legend(loc="upper left", framealpha=0.9)

    if not headless:
        plt.ion()
        fig.show()
        fig.canvas.draw()
        fig.canvas.flush_events()

    def redraw(edges=None, path=None, state=None, msg: str = "") -> None:
        if edges is not None:
            xs, ys = _edges_xy(edges)
            tree_ln.set_data(xs, ys)
        if path is not None and len(path):
            path_ln.set_data(path[:, 0], path[:, 1])
        if state is not None:
            craft.set_xy(_craft_polygon(float(state[0]), float(state[1]), float(state[2])))
        status.set_text(msg)
        fig.canvas.draw_idle()
        if not headless:
            fig.canvas.flush_events()
            plt.pause(0.001)

    # --- Phase 1: grow the tree ---
    if snapshots:
        stride = max(1, len(snapshots) // 70)
        for i, (edges, path_xy) in enumerate(snapshots[::stride]):
            step_start = time.time()
            redraw(edges=edges, path=path_xy, msg=f"[grow] edges={len(edges)}")
            if not headless:
                elapsed = time.time() - step_start
                if elapsed < 0.02:
                    time.sleep(0.02 - elapsed)
        redraw(edges=result.edges, msg=f"[grow] edges={len(result.edges)}  done")

    # --- Phase 2: playback along the kinodynamic path ---
    if result.success:
        ps = result.path_states
        step = max(1, len(ps) // 120)
        for k in range(0, len(ps), step):
            step_start = time.time()
            s = ps[k]
            redraw(
                edges=result.edges,
                path=ps[: k + 1, :2],
                state=s,
                msg=f"[play] t={k * 0.05:5.2f}s  v={s[3]:+.2f} m/s  θ={s[2]:+.2f}",
            )
            if not headless:
                elapsed = time.time() - step_start
                if elapsed < 0.03:
                    time.sleep(0.03 - elapsed)
        redraw(
            edges=result.edges,
            path=ps[:, :2],
            state=ps[-1],
            msg=f"[play] done  T={len(ps) * 0.05:.1f}s  nodes={result.n_nodes}",
        )

    out = FIG_DIR / "hovercraft_kinodynamic_rrt.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)

    if not headless:
        print("Close the figure window to finish.")
        plt.ioff()
        plt.show()
    else:
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--headless", action="store_true", help="no live window; save final figure")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    set_seed(args.seed)

    result, snapshots = plan(seed=args.seed)
    if not result.success:
        print("Planning failed — try another --seed.")
        return 1
    animate(result, snapshots, args.headless)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
