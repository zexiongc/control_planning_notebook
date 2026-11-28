#!/usr/bin/env python3
"""Plan with A* then track with unicycle LQR / MPC (Matplotlib).

Usage
-----
  python tutorials/plan_track_unicycle.py
  python tutorials/plan_track_unicycle.py --headless
  python tutorials/plan_track_unicycle.py mpc
  python tutorials/plan_track_unicycle.py compare

Pipeline
--------
1. A* on the shared 2-D occupancy grid (same map as ``planning_2d``).
2. Time-parameterize the path at nominal speed → ``(x,y,θ,v,ω)`` reference.
3. Track with LTV LQR and/or linear MPC (same design as figure-8 demos).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np

from control_planning.controllers.lqr import discrete_lqr
from control_planning.controllers.mpc import LinearMPC
from control_planning.planners import GridMap, RectObstacle, astar
from control_planning.systems.diff_drive import DiffDriveKinematics
from control_planning.utils.paths import ensure_repo_on_path
from control_planning.utils.seed import set_seed

ensure_repo_on_path()
FIG_DIR = REPO / "docs" / "images"
FIG_DIR.mkdir(parents=True, exist_ok=True)

METHODS = ("lqr", "mpc", "compare")

# Same map as planning_2d.
XMIN, XMAX, YMIN, YMAX = 0.0, 10.0, 0.0, 8.0
RESOLUTION = 0.20
START_XY = np.array([0.8, 0.8])
GOAL_XY = np.array([9.2, 7.2])
OBSTACLES = (
    RectObstacle(2.2, 3.6, 0.0, 5.2),
    RectObstacle(5.0, 6.4, 2.5, 8.0),
    RectObstacle(7.0, 8.2, 0.0, 4.0),
)

DT = 0.05
V_NOM = 0.55
N_HORIZON = 18
Q = np.diag([40.0, 40.0, 8.0])
R = np.diag([0.2, 0.08])
V_MIN, V_MAX = 0.05, 0.75
W_MIN, W_MAX = -1.6, 1.6

_STYLE = {
    "mpc": dict(color="#2a6fbb", edge="#0b2a4a", nose="#6aa8e8", label="MPC", c="C0"),
    "lqr": dict(color="#d4781c", edge="#5a2a0a", nose="#f0a85a", label="LQR", c="C1"),
}


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def _unicycle_linearize(theta: float, v: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    c, s = np.cos(theta), np.sin(theta)
    A = np.array([[0.0, 0.0, -v * s], [0.0, 0.0, v * c], [0.0, 0.0, 0.0]])
    B = np.array([[c, 0.0], [s, 0.0], [0.0, 1.0]])
    return np.eye(3) + A * dt, B * dt


def _car_polygon(x, y, theta, length=0.28, width=0.16):
    hx, hy = 0.5 * length, 0.5 * width
    corners = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    c, s = np.cos(theta), np.sin(theta)
    return corners @ np.array([[c, -s], [s, c]]).T + np.array([x, y])


def _nose_polygon(x, y, theta, length=0.28, width=0.16):
    hx, hy = 0.5 * length, 0.5 * width
    nose = np.array([[hx, 0.0], [hx + 0.12, 0.5 * hy], [hx + 0.12, -0.5 * hy]])
    c, s = np.cos(theta), np.sin(theta)
    return nose @ np.array([[c, -s], [s, c]]).T + np.array([x, y])


def time_parameterize(path_xy: np.ndarray, v_nom: float = V_NOM, dt: float = DT):
    """Arc-length resample → unicycle reference ``X (T,3), U (T-1,2)``."""
    path = np.asarray(path_xy, dtype=float)
    if len(path) < 2:
        raise ValueError("path too short")
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    n = max(2, int(np.ceil(total / (v_nom * dt))) + 1)
    s_q = np.linspace(0.0, total, n)
    x = np.interp(s_q, s, path[:, 0])
    y = np.interp(s_q, s, path[:, 1])
    th = np.unwrap(np.arctan2(np.gradient(y, s_q), np.gradient(x, s_q)))
    v = np.clip(np.gradient(s_q, dt), V_MIN, V_MAX)
    w = np.clip(np.gradient(th, dt), W_MIN, W_MAX)
    X = np.column_stack([x, y, np.array([_wrap(t) for t in th])])
    U = np.column_stack([v[:-1], w[:-1]])
    if len(U) == 0:
        U = np.zeros((0, 2))
    else:
        U[-1] = U[-2] if len(U) > 1 else U[-1]
    return np.arange(n) * dt, X, U


def _control_step(mode, x, x_r, u_r, Ad, Bd):
    e = np.array([x[0] - x_r[0], x[1] - x_r[1], _wrap(x[2] - x_r[2])])
    if mode == "lqr":
        K, _ = discrete_lqr(Ad, Bd, Q, R)
        du = -(K @ e)
    else:
        mpc = LinearMPC(
            A=Ad,
            B=Bd,
            Q=Q,
            R=R,
            N=N_HORIZON,
            u_min=np.array([V_MIN - u_r[0], W_MIN - u_r[1]]),
            u_max=np.array([V_MAX - u_r[0], W_MAX - u_r[1]]),
        )
        du = np.asarray(mpc.apply(e, x_ref=np.zeros((N_HORIZON + 1, 3))), dtype=float).ravel()
    v = float(np.clip(u_r[0] + du[0], V_MIN, V_MAX))
    w = float(np.clip(u_r[1] + du[1], W_MIN, W_MAX))
    return np.array([v, w])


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
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    return plt, Polygon, Rectangle


def _draw_map(ax, Rectangle):
    ax.set_xlim(XMIN - 0.2, XMAX + 0.2)
    ax.set_ylim(YMIN - 0.2, YMAX + 0.2)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)
    for obs in OBSTACLES:
        ax.add_patch(
            Rectangle(
                (obs.xmin, obs.ymin),
                obs.xmax - obs.xmin,
                obs.ymax - obs.ymin,
                facecolor="#2b2b2b",
                edgecolor="0.15",
                lw=1.0,
                zorder=2,
            )
        )
    ax.plot(START_XY[0], START_XY[1], "o", color="#1b7837", ms=9, zorder=6, label="start")
    ax.plot(GOAL_XY[0], GOAL_XY[1], "*", color="#c44536", ms=14, zorder=6, label="goal")


def plan_reference():
    world = GridMap(XMIN, XMAX, YMIN, YMAX, RESOLUTION, OBSTACLES)
    res = astar(world, tuple(START_XY), tuple(GOAL_XY))
    if not res.success:
        raise RuntimeError("A* failed")
    t, X, U = time_parameterize(res.path_xy)
    print(f"A* path pts={len(res.path_xy)}  ref T={t[-1]:.1f}s  explored={len(res.explored_xy)}")
    return res, t, X, U


def run_compare(modes: tuple[str, ...], headless: bool) -> None:
    plt, Polygon, Rectangle = _setup_matplotlib(headless)
    res, t_ref, X_ref, U_ref = plan_reference()
    plant = DiffDriveKinematics(dt=DT)
    n_steps = len(t_ref) - 1

    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    fig.suptitle("Plan → track — A* path + unicycle " + " / ".join(m.upper() for m in modes))
    _draw_map(ax, Rectangle)
    ax.plot(res.path_xy[:, 0], res.path_xy[:, 1], "k--", lw=1.5, alpha=0.7, zorder=3, label="A* path")
    ax.plot(X_ref[:, 0], X_ref[:, 1], color="0.45", lw=1.0, alpha=0.5, zorder=3, label="timed ref")

    # Offset initial pose a bit to show recovery.
    x0 = X_ref[0].copy()
    x0[0] -= 0.15
    x0[1] += 0.12
    x0[2] = _wrap(float(x0[2]) - 0.35)

    tracks = {}
    for mode in modes:
        st = _STYLE[mode]
        (ln,) = ax.plot([], [], "-", color=st["color"], lw=2.2, zorder=4, label=st["label"])
        body = Polygon(
            _car_polygon(x0[0], x0[1], x0[2]),
            closed=True,
            facecolor=st["color"],
            edgecolor=st["edge"],
            lw=1.2,
            zorder=5,
            alpha=0.95,
        )
        nose = Polygon(
            _nose_polygon(x0[0], x0[1], x0[2]),
            closed=True,
            facecolor=st["nose"],
            edgecolor=st["edge"],
            lw=1.0,
            zorder=6,
        )
        ax.add_patch(body)
        ax.add_patch(nose)
        tracks[mode] = dict(x=x0.copy(), xy=[x0[:2].copy()], ln=ln, body=body, nose=nose)

    ax.legend(loc="upper right", framealpha=0.9)
    status = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=10, family="monospace")

    if not headless:
        plt.ion()
        fig.show()
        fig.canvas.draw()
        fig.canvas.flush_events()

    for k in range(n_steps):
        step_start = time.time()
        x_r, u_r = X_ref[k], U_ref[k]
        Ad, Bd = _unicycle_linearize(float(x_r[2]), float(u_r[0]), DT)
        for mode in modes:
            tr = tracks[mode]
            tr["x"] = plant.step(tr["x"], _control_step(mode, tr["x"], x_r, u_r, Ad, Bd))
            tr["xy"].append(tr["x"][:2].copy())
            if k % 2 == 0 or k == n_steps - 1:
                xy = np.asarray(tr["xy"])
                tr["ln"].set_data(xy[:, 0], xy[:, 1])
                tr["body"].set_xy(_car_polygon(float(tr["x"][0]), float(tr["x"][1]), float(tr["x"][2])))
                tr["nose"].set_xy(_nose_polygon(float(tr["x"][0]), float(tr["x"][1]), float(tr["x"][2])))
        if k % 2 == 0 or k == n_steps - 1:
            status.set_text(f"t={t_ref[k]:5.2f}s / {t_ref[-1]:.1f}s")
            fig.canvas.draw_idle()
            if not headless:
                fig.canvas.flush_events()
                plt.pause(0.001)
                elapsed = time.time() - step_start
                if elapsed < DT:
                    time.sleep(DT - elapsed)

    for mode in modes:
        xy = np.asarray(tracks[mode]["xy"])
        err = np.linalg.norm(xy - X_ref[: len(xy), :2], axis=1)
        print(f"{mode.upper()} mean |xy|={err.mean():.3f} m  final={err[-1]:.3f}  max={err.max():.3f}")

    out = FIG_DIR / ("plan_track_unicycle_compare.png" if len(modes) > 1 else f"plan_track_unicycle_{modes[0]}.png")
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
    parser.add_argument("method", nargs="?", choices=METHODS, default="compare")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    set_seed(0)
    modes = ("lqr", "mpc") if args.method == "compare" else (args.method,)
    print(f"Plan→track [{'+'.join(modes)}] [{'headless' if args.headless else 'live-plot'}]")
    run_compare(modes, args.headless)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
