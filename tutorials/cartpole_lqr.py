#!/usr/bin/env python3
"""Cart-pole upright balancing with discrete LQR (MuJoCo plant + Matplotlib stick figure).

Usage
-----
  python tutorials/cartpole_lqr.py
  python tutorials/cartpole_lqr.py --headless

Linearize the MuJoCo plant about the upright equilibrium
``[cart_x, pole_angle, cart_v, pole_ω] = 0`` via finite differences, design
discrete LQR ``u = -K x``, then close the loop with ``mj_step``.

Realtime Matplotlib animation: stick-figure cart-pole + pole-angle plot
(θ_ref = 0 upright). Plain ``python``, not mjpython.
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

from control_planning.controllers.lqr import discrete_lqr
from control_planning.systems.linearize_mujoco import discrete_linearize
from control_planning.systems.mujoco_sim import MujocoSim
from control_planning.utils.paths import SIMPLE_MODELS_DIR, ensure_repo_on_path
from control_planning.utils.seed import set_seed

ensure_repo_on_path()
FIG_DIR = REPO / "docs" / "images"
FIG_DIR.mkdir(parents=True, exist_ok=True)

POLE_LENGTH = 1.0  # matches models/simple/cartpole.xml capsule fromto


def _tip(x: float, theta: float, length: float = POLE_LENGTH) -> tuple[np.ndarray, np.ndarray]:
    """Cart hinge and pole tip in the side-view (x, z) plane; θ=0 upright."""
    cart = np.array([x, 0.0])
    tip = cart + np.array([length * np.sin(theta), length * np.cos(theta)])
    return cart, tip


def run_cartpole_lqr(headless: bool) -> None:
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
            print("No GUI matplotlib backend found; falling back to Agg (no live window).")
        else:
            print(f"Matplotlib backend: {chosen}")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    sim = MujocoSim(SIMPLE_MODELS_DIR / "cartpole.xml")
    model, data = sim.model, sim.data
    dt = sim.dt

    # Discrete linearization about upright equilibrium, then LQR.
    Ad, Bd = discrete_linearize(model, data, np.zeros(2), np.zeros(2), np.zeros(1))
    Q = np.diag([1.0, 25.0, 0.5, 1.0])  # weight pole angle heavily
    R = np.array([[0.05]])
    K, _ = discrete_lqr(Ad, Bd, Q, R)
    print("LQR K:", np.asarray(K).ravel())

    theta_ref = 0.0
    x0_cart = 0.0
    theta0 = 0.15
    u_min, u_max = float(model.actuator_ctrlrange[0, 0]), float(model.actuator_ctrlrange[0, 1])
    horizon = 6.0
    n_steps = int(round(horizon / dt))

    fig = plt.figure(figsize=(10.0, 6.4), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.4, 1.0], hspace=0.28)
    ax_scene = fig.add_subplot(gs[0, 0])
    ax_ang = fig.add_subplot(gs[1, 0])
    fig.suptitle(f"Cart-pole discrete LQR  (θ_ref={theta_ref}, tip θ0={theta0} rad)")

    ax_scene.set_xlim(-1.8, 1.8)
    ax_scene.set_ylim(-0.35, POLE_LENGTH + 0.35)
    ax_scene.set_aspect("equal")
    ax_scene.set_xlabel("x (m)")
    ax_scene.set_ylabel("z (m)")
    ax_scene.axhline(0.0, color="0.55", lw=1.0, zorder=0)
    ax_scene.grid(True, alpha=0.25)
    ax_scene.plot([0.0, 0.0], [0.0, POLE_LENGTH], "k--", lw=1.2, alpha=0.35, label="upright")

    cart_w, cart_h = 0.28, 0.12
    cart_patch = FancyBboxPatch(
        (-cart_w / 2, -cart_h),
        cart_w,
        cart_h,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#3d5a80",
        edgecolor="#1b2838",
        lw=1.5,
        zorder=3,
    )
    ax_scene.add_patch(cart_patch)
    (rod_ln,) = ax_scene.plot([], [], "-", color="#c44536", lw=3.5, solid_capstyle="round", zorder=4)
    (tip_sc,) = ax_scene.plot([], [], "o", color="#c44536", ms=7, zorder=5)
    time_txt = ax_scene.text(
        0.02, 0.96, "", transform=ax_scene.transAxes, va="top", fontsize=10, family="monospace"
    )
    ax_scene.legend(loc="upper right", framealpha=0.9)

    ax_ang.set_xlabel("time (s)")
    ax_ang.set_ylabel("pole angle (rad)")
    ax_ang.set_xlim(0.0, horizon)
    ax_ang.set_ylim(-0.4, 0.4)
    ax_ang.grid(True, alpha=0.3)
    (ref_ln,) = ax_ang.plot([], [], "k--", lw=1.8, label="θ_ref (upright)")
    (th_ln,) = ax_ang.plot([], [], color="#c44536", lw=2.0, label="θ")
    ax_ang.legend(loc="upper right")

    if not headless:
        plt.ion()
        fig.show()
        fig.canvas.draw()
        fig.canvas.flush_events()

    t_hist: list[float] = [0.0]
    th_hist: list[float] = [theta0]
    ref_hist: list[float] = [theta_ref]

    def control(x: np.ndarray) -> float:
        u = float((-K @ x).ravel()[0])
        return float(np.clip(u, u_min, u_max))

    def redraw() -> None:
        x = float(data.qpos[0])
        theta = float(data.qpos[1])
        cart, tip = _tip(x, theta)
        cart_patch.set_x(cart[0] - cart_w / 2)
        rod_ln.set_data([cart[0], tip[0]], [cart[1], tip[1]])
        tip_sc.set_data([tip[0]], [tip[1]])
        cx = float(np.clip(x, -1.0, 1.0))
        ax_scene.set_xlim(cx - 1.6, cx + 1.6)
        time_txt.set_text(f"t={t_hist[-1]:5.2f}s   θ={theta:+.3f} rad")
        ref_ln.set_data(t_hist, ref_hist)
        th_ln.set_data(t_hist, th_hist)
        fig.canvas.draw_idle()
        if not headless:
            fig.canvas.flush_events()
            plt.pause(0.001)

    mujoco.mj_resetData(model, data)
    data.qpos[:] = np.array([x0_cart, theta0])
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    redraw()

    print("Cart-pole LQR — mj_step plant + Matplotlib stick figure")
    for k in range(n_steps):
        step_start = time.time()
        x = np.concatenate([data.qpos.copy(), data.qvel.copy()])
        data.ctrl[:] = control(x)
        mujoco.mj_step(model, data)
        t_hist.append(float(data.time))
        th_hist.append(float(data.qpos[1]))
        ref_hist.append(theta_ref)
        if k % 2 == 0 or k == n_steps - 1:
            redraw()
        if not headless:
            elapsed = time.time() - step_start
            if elapsed < dt:
                time.sleep(dt - elapsed)

    out = FIG_DIR / "cartpole_lqr.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)
    print(
        f"final θ={th_hist[-1]:+.4f} rad | θ_ref={theta_ref} | "
        f"|error|={abs(th_hist[-1] - theta_ref):.4f} rad"
    )
    if not headless:
        print("Close the figure window to finish.")
        plt.ioff()
        plt.show()
    else:
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--headless", action="store_true", help="no live window")
    args = parser.parse_args()
    set_seed(0)
    print(f"Cart-pole LQR [{'headless' if args.headless else 'live-plot'}]")
    run_cartpole_lqr(args.headless)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
