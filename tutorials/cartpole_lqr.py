#!/usr/bin/env python3
"""Cart-pole upright balancing with discrete LQR in MuJoCo + live Matplotlib.

Usage
-----
  python tutorials/cartpole_lqr.py
  python tutorials/cartpole_lqr.py --headless

Linearize the MuJoCo plant about the upright equilibrium
``[cart_x, pole_angle, cart_v, pole_ω] = 0`` via finite differences, design
discrete LQR ``u = -K x``, then close the loop with ``mj_step``.

Realtime plot: pole-angle reference (dashed, 0 = upright) vs measured angle.
Uses offscreen MuJoCo Renderer + Matplotlib (plain ``python``, not mjpython).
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

    sim = MujocoSim(SIMPLE_MODELS_DIR / "cartpole.xml")
    model, data = sim.model, sim.data
    dt = sim.dt

    # Discrete linearization about upright equilibrium, then LQR.
    q_eq = np.zeros(2)
    v_eq = np.zeros(2)
    u_eq = np.zeros(1)
    Ad, Bd = discrete_linearize(model, data, q_eq, v_eq, u_eq)
    Q = np.diag([1.0, 25.0, 0.5, 1.0])  # weight pole angle heavily
    R = np.array([[0.05]])
    K, _ = discrete_lqr(Ad, Bd, Q, R)
    print("LQR K:", np.asarray(K).ravel())

    theta_ref = 0.0  # upright
    x0_cart = 0.0
    theta0 = 0.15  # small tip (rad)
    u_min, u_max = float(model.actuator_ctrlrange[0, 0]), float(model.actuator_ctrlrange[0, 1])
    horizon = 6.0
    n_steps = int(round(horizon / dt))

    renderer = None
    cam = None
    try:
        renderer = mujoco.Renderer(model, height=360, width=640)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.lookat[:] = [0.0, 0.0, 0.5]
        cam.distance = 3.0
        cam.elevation = -10
        cam.azimuth = 90
    except Exception as exc:  # noqa: BLE001
        print(f"MuJoCo Renderer unavailable ({exc}); angle plot only.")

    if renderer is not None:
        fig, (ax_scene, ax_ang) = plt.subplots(
            2, 1, figsize=(8, 7), gridspec_kw={"height_ratios": [1.2, 1.0]}
        )
        ax_scene.set_title("MuJoCo render (cart-pole)")
        ax_scene.axis("off")
        scene_img = ax_scene.imshow(np.zeros((360, 640, 3), dtype=np.uint8))
    else:
        fig, ax_ang = plt.subplots(figsize=(8, 3.5))
        scene_img = None

    fig.suptitle(f"Cart-pole discrete LQR  (θ_ref={theta_ref}, tip θ0={theta0} rad)")
    ax_ang.set_xlabel("time (s)")
    ax_ang.set_ylabel("pole angle (rad)")
    ax_ang.set_xlim(0.0, horizon)
    ax_ang.set_ylim(-0.4, 0.4)
    ax_ang.grid(True, alpha=0.3)
    (ref_ln,) = ax_ang.plot([], [], "k--", lw=1.8, label="θ_ref (upright)")
    (th_ln,) = ax_ang.plot([], [], "C0-", lw=2.0, label="θ (MuJoCo)")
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
        if renderer is not None and scene_img is not None:
            # Follow the cart a bit so it stays in frame.
            cam.lookat[0] = float(data.qpos[0])
            renderer.update_scene(data, camera=cam)
            scene_img.set_data(renderer.render())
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

    print("MuJoCo cart-pole LQR — mj_step + live Matplotlib (plain python)")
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
    fig.tight_layout()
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
