#!/usr/bin/env python3
"""Unicycle obstacle avoidance: open-loop iLQR vs MPPI.

Usage
-----
  python tutorials/unicycle_trajopt.py
  python tutorials/unicycle_trajopt.py --headless
  python tutorials/unicycle_trajopt.py ilqr
  python tutorials/unicycle_trajopt.py mppi
  python tutorials/unicycle_trajopt.py compare

Same plant, map, and soft cost. iLQR is local / derivative-based; MPPI is
sampling-based (no gradients). Warm start is a straight drive through the
obstacles so both must bend around them.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np

from control_planning.optimizers import ILQR, MPPI
from control_planning.systems.diff_drive import DiffDriveKinematics
from control_planning.utils.paths import ensure_repo_on_path
from control_planning.utils.seed import set_seed

ensure_repo_on_path()
FIG_DIR = REPO / "docs" / "images"
FIG_DIR.mkdir(parents=True, exist_ok=True)

METHODS = ("ilqr", "mppi", "compare")

DT = 0.10
N_HORIZON = 140
V_NOM = 0.70
V_MIN, V_MAX = 0.08, 0.90
W_MIN, W_MAX = -1.8, 1.8
U_MIN = np.array([V_MIN, W_MIN])
U_MAX = np.array([V_MAX, W_MAX])

XMIN, XMAX, YMIN, YMAX = 0.0, 10.0, 0.0, 8.0
START = np.array([0.7, 1.2, 0.55])
GOAL = np.array([9.2, 6.8, 0.4])
# (cx, cy, radius) — path must bend around these.
CIRCLES = (
    (3.2, 2.4, 1.00),
    (5.4, 5.2, 1.10),
    (7.2, 2.8, 0.90),
)
OBS_WEIGHT = 35.0
OBS_MARGIN = 0.22  # inflate radius for robot footprint

# Weak running state cost; strong terminal — avoid “pulling through” obstacles.
Q = np.diag([0.15, 0.15, 0.02])
R = np.diag([0.04, 0.02])
QF = np.diag([120.0, 120.0, 12.0])

_STYLE = {
    "ilqr": dict(color="#2a6fbb", edge="#0b2a4a", nose="#6aa8e8", label="iLQR"),
    "mppi": dict(color="#c44536", edge="#5a1a12", nose="#e88a7a", label="MPPI"),
}


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def _car_polygon(x, y, theta, length=0.30, width=0.18):
    hx, hy = 0.5 * length, 0.5 * width
    corners = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    c, s = np.cos(theta), np.sin(theta)
    return corners @ np.array([[c, -s], [s, c]]).T + np.array([x, y])


def _nose_polygon(x, y, theta, length=0.30, width=0.18):
    hx, hy = 0.5 * length, 0.5 * width
    nose = np.array([[hx, 0.0], [hx + 0.12, 0.5 * hy], [hx + 0.12, -0.5 * hy]])
    c, s = np.cos(theta), np.sin(theta)
    return nose @ np.array([[c, -s], [s, c]]).T + np.array([x, y])


def soft_obstacle(x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Quadratic hinge on circle penetration: ``w * max(0, r² - d²)²``.

    Hessian uses a Gauss–Newton approximation (PSD) so iLQR stays stable.
    """
    c = 0.0
    lx = np.zeros(3)
    lxx = np.zeros((3, 3))
    px, py = float(x[0]), float(x[1])
    for cx, cy, r in CIRCLES:
        rr = r + OBS_MARGIN
        dx, dy = px - cx, py - cy
        gap = rr * rr - (dx * dx + dy * dy)
        if gap <= 0.0:
            continue
        w = OBS_WEIGHT
        c += w * gap * gap
        ddx, ddy = -2.0 * dx, -2.0 * dy
        # dc = 2 w gap * d(gap)
        g = 2.0 * w * gap
        lx[0] += g * ddx
        lx[1] += g * ddy
        # GN: 2 w * outer(d gap, d gap)
        lxx[0, 0] += 2.0 * w * ddx * ddx
        lxx[1, 1] += 2.0 * w * ddy * ddy
        lxx[0, 1] += 2.0 * w * ddx * ddy
        lxx[1, 0] = lxx[0, 1]
    return c, lx, lxx


def stage_cost_scalar(x: np.ndarray, u: np.ndarray, k: int = 0) -> float:
    e = np.asarray(x, dtype=float) - GOAL
    e[2] = _wrap(float(e[2]))
    c_obs, _, _ = soft_obstacle(x)
    return float(e @ Q @ e + u @ R @ u + c_obs)


def terminal_cost_scalar(x: np.ndarray) -> float:
    e = np.asarray(x, dtype=float) - GOAL
    e[2] = _wrap(float(e[2]))
    c_obs, _, _ = soft_obstacle(x)
    return float(e @ QF @ e + c_obs)


def warm_start(plant: DiffDriveKinematics) -> np.ndarray:
    """Constant forward speed, heading toward goal — crosses obstacles."""
    th_g = np.arctan2(GOAL[1] - START[1], GOAL[0] - START[0])
    us = np.zeros((N_HORIZON, 2))
    x = START.copy()
    for k in range(N_HORIZON):
        e_th = _wrap(th_g - float(x[2]))
        us[k] = [V_NOM, float(np.clip(1.2 * e_th, W_MIN, W_MAX))]
        x = plant.step(x, us[k])
    return us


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
    from matplotlib.patches import Circle, Polygon

    return plt, Circle, Polygon


def _draw_world(ax, Circle):
    ax.set_xlim(XMIN - 0.2, XMAX + 0.2)
    ax.set_ylim(YMIN - 0.2, YMAX + 0.2)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)
    for cx, cy, r in CIRCLES:
        ax.add_patch(
            Circle(
                (cx, cy),
                r,
                facecolor="#2b2b2b",
                edgecolor="0.15",
                lw=1.0,
                zorder=2,
            )
        )
        ax.add_patch(
            Circle(
                (cx, cy),
                r + OBS_MARGIN,
                fill=False,
                ls="--",
                color="0.45",
                lw=0.9,
                zorder=2,
            )
        )
    ax.plot(START[0], START[1], "o", color="#1b7837", ms=9, zorder=6, label="start")
    ax.plot(GOAL[0], GOAL[1], "*", color="#c44536", ms=14, zorder=6, label="goal")


def _dyn(plant: DiffDriveKinematics):
    def f(x, u):
        return plant.step(x, np.clip(np.asarray(u, dtype=float), U_MIN, U_MAX))

    return f


def solve_ilqr(plant: DiffDriveKinematics, u0: np.ndarray):
    solver = ILQR(
        f=_dyn(plant),
        n=3,
        m=2,
        N=N_HORIZON,
        Q=Q,
        R=R,
        Qf=QF,
        x_goal=GOAL,
        angle_idx=(2,),
        extra_state=soft_obstacle,
        max_iter=80,
        tol=1e-4,
        alphas=(1.0, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01, 0.005),
    )
    t0 = time.time()
    res = solver.solve(START, u_init=u0)
    us = np.clip(res.us, U_MIN, U_MAX)
    print(
        f"iLQR: {time.time()-t0:.2f}s  iters={len(res.costs)-1}  cost={res.costs[-1]:.2f}  "
        f"final|xy|={np.linalg.norm(res.xs[-1, :2] - GOAL[:2]):.3f}"
    )
    return res.xs, us, res.costs


def solve_mppi(plant: DiffDriveKinematics, u0: np.ndarray):
    solver = MPPI(
        f=_dyn(plant),
        stage_cost=stage_cost_scalar,
        terminal_cost=terminal_cost_scalar,
        n=3,
        m=2,
        N=N_HORIZON,
        noise_std=np.array([0.28, 0.85]),
        temperature=0.7,
        n_samples=280,
        n_iters=80,
        noise_decay=0.975,
        u_min=U_MIN,
        u_max=U_MAX,
        seed=1,
    )
    t0 = time.time()
    res = solver.solve(START, u_init=u0)
    print(
        f"MPPI: {time.time()-t0:.2f}s  iters={len(res.costs)-1}  cost={res.costs[-1]:.2f}  "
        f"final|xy|={np.linalg.norm(res.xs[-1, :2] - GOAL[:2]):.3f}"
    )
    return res.xs, res.us, res.costs


def run(modes: tuple[str, ...], headless: bool) -> None:
    plt, Circle, Polygon = _setup_matplotlib(headless)
    plant = DiffDriveKinematics(dt=DT)
    u0 = warm_start(plant)
    xs_warm = plant.simulate(START, u0)

    results = {}
    if "ilqr" in modes:
        results["ilqr"] = solve_ilqr(plant, u0)
    if "mppi" in modes:
        results["mppi"] = solve_mppi(plant, u0)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6), layout="constrained")
    ax_map, ax_cost = axes
    fig.suptitle("Unicycle trajopt — obstacle avoidance (iLQR vs MPPI)")

    _draw_world(ax_map, Circle)
    ax_map.plot(xs_warm[:, 0], xs_warm[:, 1], color="0.55", ls=":", lw=1.4, label="warm start", zorder=3)

    cars = {}
    max_T = 0
    for mode, (xs, us, costs) in results.items():
        st = _STYLE[mode]
        ax_map.plot(xs[:, 0], xs[:, 1], "-", color=st["color"], lw=2.3, zorder=4, label=st["label"])
        body = Polygon(
            _car_polygon(xs[0, 0], xs[0, 1], xs[0, 2]),
            closed=True,
            facecolor=st["color"],
            edgecolor=st["edge"],
            lw=1.2,
            zorder=5,
            alpha=0.95,
        )
        nose = Polygon(
            _nose_polygon(xs[0, 0], xs[0, 1], xs[0, 2]),
            closed=True,
            facecolor=st["nose"],
            edgecolor=st["edge"],
            lw=1.0,
            zorder=6,
        )
        ax_map.add_patch(body)
        ax_map.add_patch(nose)
        cars[mode] = dict(xs=xs, body=body, nose=nose)
        max_T = max(max_T, len(xs))
        ax_cost.plot(costs, color=st["color"], lw=2.0, label=st["label"])

    ax_map.legend(loc="upper left", framealpha=0.9, fontsize=9)
    ax_map.set_xlabel("x (m)")
    ax_map.set_ylabel("y (m)")
    status = ax_map.text(0.02, 0.02, "", transform=ax_map.transAxes, va="bottom", fontsize=10, family="monospace")

    ax_cost.set_title("optimizer cost history")
    ax_cost.set_xlabel("iteration")
    ax_cost.set_ylabel("cost")
    ax_cost.grid(True, alpha=0.3)
    ax_cost.legend(loc="upper right")

    if not headless:
        plt.ion()
        fig.show()
        fig.canvas.draw()
        fig.canvas.flush_events()

    step = max(1, max_T // 80)
    for k in range(0, max_T, step):
        step_start = time.time()
        for mode, car in cars.items():
            xs = car["xs"]
            i = min(k, len(xs) - 1)
            car["body"].set_xy(_car_polygon(float(xs[i, 0]), float(xs[i, 1]), float(xs[i, 2])))
            car["nose"].set_xy(_nose_polygon(float(xs[i, 0]), float(xs[i, 1]), float(xs[i, 2])))
        status.set_text(f"t={k * DT:5.2f}s")
        fig.canvas.draw_idle()
        if not headless:
            fig.canvas.flush_events()
            plt.pause(0.001)
            elapsed = time.time() - step_start
            if elapsed < 0.03:
                time.sleep(0.03 - elapsed)

    out = FIG_DIR / ("unicycle_trajopt_compare.png" if len(modes) > 1 else f"unicycle_trajopt_{modes[0]}.png")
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
    modes = ("ilqr", "mppi") if args.method == "compare" else (args.method,)
    print(f"Unicycle trajopt [{'+'.join(modes)}] [{'headless' if args.headless else 'live-plot'}]")
    run(modes, args.headless)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
