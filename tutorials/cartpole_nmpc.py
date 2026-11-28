#!/usr/bin/env python3
"""Cart-pole balancing: receding-horizon iLQR (NMPC) vs upright LQR.

Usage
-----
  python tutorials/cartpole_nmpc.py
  python tutorials/cartpole_nmpc.py --headless

Plant: nonlinear NumPy cart-pole. NMPC = short-horizon iLQR solved every
step about the *current* state (goal = upright), apply first control, shift.
Compared to a single discrete LQR gain designed once at upright — same Q/R
stage weights and ``|u|≤u_max``.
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
from control_planning.optimizers.ilqr import ILQR
from control_planning.systems.cartpole import CartPole
from control_planning.utils.paths import ensure_repo_on_path
from control_planning.utils.seed import set_seed

ensure_repo_on_path()
FIG_DIR = REPO / "docs" / "images"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DT = 0.02
N_HORIZON = 28
Q = np.diag([1.0, 30.0, 0.5, 1.5])
R = np.array([[0.08]])
QF = np.diag([5.0, 80.0, 2.0, 4.0])
THETA0 = 0.55
U_MAX = 50.0
HORIZON = 6.0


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
    from matplotlib.patches import FancyBboxPatch

    return plt, FancyBboxPatch


def _nmpc_step(plant: CartPole, x: np.ndarray, u_warm: np.ndarray | None) -> tuple[float, np.ndarray]:
    """Solve short-horizon iLQR from ``x`` to upright; return (u0, us)."""

    def f(state, control):
        return plant.step(state, float(np.asarray(control).ravel()[0]))

    if u_warm is None or len(u_warm) != N_HORIZON:
        u_init = np.zeros((N_HORIZON, 1))
    else:
        u_init = np.vstack([u_warm[1:], u_warm[-1:]])

    solver = ILQR(
        f=f,
        n=4,
        m=1,
        N=N_HORIZON,
        Q=Q,
        R=R,
        Qf=QF,
        x_goal=np.zeros(4),
        angle_idx=(1,),
        max_iter=12,
        tol=1e-4,
        alphas=(1.0, 0.5, 0.25, 0.1, 0.05, 0.01),
    )
    res = solver.solve(x, u_init=u_init)
    us = np.clip(res.us, -U_MAX, U_MAX)
    return float(us[0, 0]), us


def run(headless: bool) -> None:
    plt, FancyBboxPatch = _setup_matplotlib(headless)
    plant = CartPole(dt=DT, u_max=U_MAX)

    Ad0, Bd0 = plant.discrete_linearize()
    K, _ = discrete_lqr(Ad0, Bd0, Q, R)
    print("Upright LQR K:", np.asarray(K).ravel())

    n_steps = int(round(HORIZON / DT))
    x_mpc = np.array([0.0, THETA0, 0.0, 0.0])
    x_lqr = x_mpc.copy()
    u_warm = None

    t_hist = [0.0]
    th_mpc = [THETA0]
    th_lqr = [THETA0]
    u_mpc_h = [0.0]
    u_lqr_h = [0.0]
    xs_m = [x_mpc.copy()]
    xs_l = [x_lqr.copy()]

    print(f"Simulating {n_steps} steps (NMPC iLQR horizon={N_HORIZON})…")
    for k in range(n_steps):
        u_m, u_warm = _nmpc_step(plant, x_mpc, u_warm)
        u_l = float(np.clip((-K @ x_lqr).ravel()[0], -U_MAX, U_MAX))
        x_mpc = plant.step(x_mpc, u_m)
        x_lqr = plant.step(x_lqr, u_l)
        t_hist.append((k + 1) * DT)
        th_mpc.append(float(x_mpc[1]))
        th_lqr.append(float(x_lqr[1]))
        u_mpc_h.append(u_m)
        u_lqr_h.append(u_l)
        xs_m.append(x_mpc.copy())
        xs_l.append(x_lqr.copy())

    xs_m = np.asarray(xs_m)
    xs_l = np.asarray(xs_l)

    fig = plt.figure(figsize=(11.0, 6.8), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0])
    ax_scene = fig.add_subplot(gs[0, :])
    ax_ang = fig.add_subplot(gs[1, 0])
    ax_u = fig.add_subplot(gs[1, 1])
    fig.suptitle(f"Cart-pole NMPC (receding iLQR) vs upright LQR   θ0={THETA0} rad")

    L = plant.length
    ax_scene.set_xlim(-2.2, 2.2)
    ax_scene.set_ylim(-0.35, L + 0.35)
    ax_scene.set_aspect("equal")
    ax_scene.axhline(0.0, color="0.55", lw=1.0)
    ax_scene.grid(True, alpha=0.25)
    ax_scene.plot([0, 0], [0, L], "k--", lw=1.1, alpha=0.35, label="upright")

    cart_w, cart_h = 0.28, 0.12
    cart_m = FancyBboxPatch(
        (-cart_w / 2, -cart_h), cart_w, cart_h,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#2a6fbb", edgecolor="#0b2a4a", lw=1.3, zorder=3,
    )
    cart_l = FancyBboxPatch(
        (-cart_w / 2, -cart_h), cart_w, cart_h,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#d4781c", edgecolor="#5a2a0a", lw=1.3, zorder=3, alpha=0.85,
    )
    ax_scene.add_patch(cart_m)
    ax_scene.add_patch(cart_l)
    (rod_m,) = ax_scene.plot([], [], "-", color="#2a6fbb", lw=3.2, solid_capstyle="round", zorder=4, label="NMPC")
    (rod_l,) = ax_scene.plot([], [], "-", color="#d4781c", lw=3.2, solid_capstyle="round", zorder=4, label="LQR")
    (tip_m,) = ax_scene.plot([], [], "o", color="#2a6fbb", ms=6, zorder=5)
    (tip_l,) = ax_scene.plot([], [], "o", color="#d4781c", ms=6, zorder=5)
    time_txt = ax_scene.text(0.02, 0.96, "", transform=ax_scene.transAxes, va="top", fontsize=10, family="monospace")
    ax_scene.legend(loc="upper right", framealpha=0.9)

    ax_ang.set_title("pole angle")
    ax_ang.set_xlabel("t (s)")
    ax_ang.set_ylabel("θ (rad)")
    ax_ang.set_xlim(0, HORIZON)
    ax_ang.set_ylim(-0.25, THETA0 + 0.4)
    ax_ang.axhline(0.0, color="k", ls="--", lw=1.0, alpha=0.5)
    ax_ang.grid(True, alpha=0.3)
    (th_m_ln,) = ax_ang.plot([], [], color="#2a6fbb", lw=2.0, label="NMPC")
    (th_l_ln,) = ax_ang.plot([], [], color="#d4781c", lw=2.0, label="LQR")
    ax_ang.legend(loc="upper right")

    ax_u.set_title("cart force")
    ax_u.set_xlabel("t (s)")
    ax_u.set_ylabel("u (N)")
    ax_u.set_xlim(0, HORIZON)
    ax_u.set_ylim(-U_MAX * 1.05, U_MAX * 1.05)
    ax_u.grid(True, alpha=0.3)
    (u_m_ln,) = ax_u.plot([], [], color="#2a6fbb", lw=1.8, label="NMPC")
    (u_l_ln,) = ax_u.plot([], [], color="#d4781c", lw=1.8, label="LQR")
    ax_u.legend(loc="upper right")

    if not headless:
        plt.ion()
        fig.show()
        fig.canvas.draw()
        fig.canvas.flush_events()

    step = max(1, len(t_hist) // 100)
    for k in range(0, len(t_hist), step):
        step_start = time.time()
        cm, tm = plant.tip_positions(float(xs_m[k, 0]), float(xs_m[k, 1]))
        cl, tl = plant.tip_positions(float(xs_l[k, 0]), float(xs_l[k, 1]))
        cart_m.set_x(cm[0] - cart_w / 2)
        cart_l.set_x(cl[0] - cart_w / 2)
        rod_m.set_data([cm[0], tm[0]], [cm[1], tm[1]])
        rod_l.set_data([cl[0], tl[0]], [cl[1], tl[1]])
        tip_m.set_data([tm[0]], [tm[1]])
        tip_l.set_data([tl[0]], [tl[1]])
        cx = float(np.clip(0.5 * (xs_m[k, 0] + xs_l[k, 0]), -1.0, 1.0))
        ax_scene.set_xlim(cx - 2.0, cx + 2.0)
        th_m_ln.set_data(t_hist[: k + 1], th_mpc[: k + 1])
        th_l_ln.set_data(t_hist[: k + 1], th_lqr[: k + 1])
        u_m_ln.set_data(t_hist[: k + 1], u_mpc_h[: k + 1])
        u_l_ln.set_data(t_hist[: k + 1], u_lqr_h[: k + 1])
        time_txt.set_text(
            f"t={t_hist[k]:4.2f}s   θ_NMPC={th_mpc[k]:+.3f}   θ_LQR={th_lqr[k]:+.3f}"
        )
        fig.canvas.draw_idle()
        if not headless:
            fig.canvas.flush_events()
            plt.pause(0.001)
            elapsed = time.time() - step_start
            if elapsed < 0.02:
                time.sleep(0.02 - elapsed)

    out = FIG_DIR / "cartpole_nmpc.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)
    print(
        f"final θ  NMPC={th_mpc[-1]:+.4f}  LQR={th_lqr[-1]:+.4f}  "
        f"|θ|_NMPC max={max(abs(t) for t in th_mpc):.3f}  "
        f"|θ|_LQR max={max(abs(t) for t in th_lqr):.3f}"
    )
    if not headless:
        print("Close the figure window to finish.")
        plt.ioff()
        plt.show()
    else:
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    set_seed(0)
    print(f"Cart-pole NMPC vs LQR [{'headless' if args.headless else 'live-plot'}]")
    run(args.headless)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
