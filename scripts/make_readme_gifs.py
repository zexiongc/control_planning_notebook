#!/usr/bin/env python3
"""Render compact README showcase GIFs (animation only, no signal plots).

Usage
-----
  python scripts/make_readme_gifs.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tutorials"))

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon
from PIL import Image

from control_planning.controllers.lqr import discrete_lqr
from control_planning.systems.diff_drive import DiffDriveKinematics
from control_planning.systems.linearize_mujoco import discrete_linearize
from control_planning.systems.mujoco_sim import MujocoSim
from control_planning.utils.paths import SIMPLE_MODELS_DIR, ensure_repo_on_path
from control_planning.utils.seed import set_seed

import cartpole_lqr as cpl
import double_cartpole_ilqr as dcp
import unicycle_figure8 as uni

ensure_repo_on_path()
OUT_DIR = REPO / "docs" / "images"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 90
FRAME_EVERY = 3
DURATION_MS = 50


def _fig_to_pil(fig: plt.Figure) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _save_gif(frames: list[Image.Image], path: Path) -> None:
    if not frames:
        raise RuntimeError(f"no frames for {path}")
    q0 = frames[0].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    rest = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, palette=q0) for im in frames[1:]]
    q0.save(
        path,
        save_all=True,
        append_images=rest,
        duration=DURATION_MS,
        loop=0,
        optimize=True,
    )
    mb = path.stat().st_size / (1024 * 1024)
    print(f"saved {path}  ({len(frames)} frames, {mb:.2f} MB)")


def gif_cartpole() -> None:
    set_seed(0)
    sim = MujocoSim(SIMPLE_MODELS_DIR / "cartpole.xml")
    model, data = sim.model, sim.data
    dt = sim.dt
    Ad, Bd = discrete_linearize(model, data, np.zeros(2), np.zeros(2), np.zeros(1))
    K, _ = discrete_lqr(Ad, Bd, np.diag([1.0, 25.0, 0.5, 1.0]), np.array([[0.05]]))
    u_min, u_max = float(model.actuator_ctrlrange[0, 0]), float(model.actuator_ctrlrange[0, 1])
    theta0 = 0.15
    n_steps = int(round(4.0 / dt))
    L = cpl.POLE_LENGTH

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    fig.suptitle("Cart-pole LQR", fontsize=12)
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-0.3, L + 0.3)
    ax.set_aspect("equal")
    ax.axhline(0.0, color="0.55", lw=1.0)
    ax.grid(True, alpha=0.25)
    ax.plot([0.0, 0.0], [0.0, L], "k--", lw=1.1, alpha=0.35)
    ax.set_xticks([])
    ax.set_yticks([])

    cart_w, cart_h = 0.28, 0.12
    cart_patch = FancyBboxPatch(
        (-cart_w / 2, -cart_h),
        cart_w,
        cart_h,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#3d5a80",
        edgecolor="#1b2838",
        lw=1.4,
        zorder=3,
    )
    ax.add_patch(cart_patch)
    (rod_ln,) = ax.plot([], [], "-", color="#c44536", lw=3.2, solid_capstyle="round", zorder=4)
    (tip_sc,) = ax.plot([], [], "o", color="#c44536", ms=6, zorder=5)

    mujoco.mj_resetData(model, data)
    data.qpos[:] = np.array([0.0, theta0])
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    frames: list[Image.Image] = []

    def grab() -> None:
        x = float(data.qpos[0])
        theta = float(data.qpos[1])
        cart, tip = cpl._tip(x, theta)
        cart_patch.set_x(cart[0] - cart_w / 2)
        rod_ln.set_data([cart[0], tip[0]], [cart[1], tip[1]])
        tip_sc.set_data([tip[0]], [tip[1]])
        cx = float(np.clip(x, -0.8, 0.8))
        ax.set_xlim(cx - 1.4, cx + 1.4)
        frames.append(_fig_to_pil(fig))

    grab()
    for k in range(n_steps):
        x = np.concatenate([data.qpos.copy(), data.qvel.copy()])
        data.ctrl[:] = float(np.clip((-K @ x).ravel()[0], u_min, u_max))
        mujoco.mj_step(model, data)
        if k % FRAME_EVERY == 0 or k == n_steps - 1:
            grab()

    _save_gif(frames, OUT_DIR / "readme_cartpole_lqr.gif")
    plt.close(fig)


def gif_double_cartpole() -> None:
    set_seed(0)
    plant = dcp.DoubleCartPole(dt=dcp.DT, u_max=dcp.U_MAX)
    xs_sw, _, _ = dcp.solve_swingup(plant)
    K = dcp.upright_lqr_gain(plant)
    xs_h, _ = dcp.simulate_hold(plant, xs_sw[-1], K)
    xs = np.vstack([xs_sw, xs_h[1:]])
    t = np.arange(xs.shape[0]) * dcp.DT
    L = plant.l1 + plant.l2

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    fig.suptitle("Double cart-pole: iLQR → LQR", fontsize=12)
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-L - 0.2, L + 0.3)
    ax.set_aspect("equal")
    ax.axhline(0.0, color="0.55", lw=1.0)
    ax.grid(True, alpha=0.25)
    ax.plot([0.0, 0.0], [0.0, L], "k--", lw=1.1, alpha=0.35)
    ax.set_xticks([])
    ax.set_yticks([])

    cart_w, cart_h = 0.28, 0.12
    cart_patch = FancyBboxPatch(
        (-cart_w / 2, -cart_h),
        cart_w,
        cart_h,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#3d5a80",
        edgecolor="#1b2838",
        lw=1.4,
        zorder=3,
    )
    ax.add_patch(cart_patch)
    (rod1_ln,) = ax.plot([], [], "-", color="#e07a3d", lw=3.2, solid_capstyle="round", zorder=4)
    (rod2_ln,) = ax.plot([], [], "-", color="#c44536", lw=3.2, solid_capstyle="round", zorder=4)
    (joint_sc,) = ax.plot([], [], "o", color="#1b2838", ms=5, zorder=5)
    (tip_sc,) = ax.plot([], [], "o", color="#c44536", ms=6, zorder=5)
    time_txt = ax.text(0.02, 0.96, "", transform=ax.transAxes, va="top", fontsize=9)

    frames: list[Image.Image] = []
    for k in range(0, xs.shape[0], FRAME_EVERY):
        x, a1, a2 = float(xs[k, 0]), float(xs[k, 1]), float(xs[k, 2])
        cart, p1, p2 = plant.tip_positions(x, a1, a2)
        cart_patch.set_x(cart[0] - cart_w / 2)
        rod1_ln.set_data([cart[0], p1[0]], [cart[1], p1[1]])
        rod2_ln.set_data([p1[0], p2[0]], [p1[1], p2[1]])
        joint_sc.set_data([p1[0]], [p1[1]])
        tip_sc.set_data([p2[0]], [p2[1]])
        cx = float(np.clip(x, -1.0, 1.0))
        ax.set_xlim(cx - 1.8, cx + 1.8)
        phase = "iLQR" if k * dcp.DT <= dcp.SWING_T + 1e-9 else "LQR"
        time_txt.set_text(f"t={t[k]:4.2f}s [{phase}]")
        frames.append(_fig_to_pil(fig))

    _save_gif(frames, OUT_DIR / "readme_double_cartpole.gif")
    plt.close(fig)


def gif_unicycle_compare() -> None:
    set_seed(0)
    plant = DiffDriveKinematics(dt=uni.DT)
    _, X_ref, U_ref = uni.figure8_trajectory()
    n_steps = len(X_ref) - 1
    x0 = uni._initial_state(X_ref)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    fig.suptitle("Figure-8 car: MPC vs LQR", fontsize=12)
    ax.plot(X_ref[:, 0], X_ref[:, 1], "k--", lw=1.4, label="ref", zorder=1)
    (xy_mpc_ln,) = ax.plot([], [], "C0-", lw=2.0, label="MPC", zorder=2)
    (xy_lqr_ln,) = ax.plot([], [], "C1-", lw=2.0, label="LQR", zorder=2)

    patches = {}
    for key in ("mpc", "lqr"):
        st = uni._STYLE[key]
        body = Polygon(
            uni._car_polygon(x0[0], x0[1], x0[2]),
            closed=True,
            facecolor=st["color"],
            edgecolor=st["edge"],
            lw=1.3,
            zorder=4,
            alpha=0.95,
        )
        nose = Polygon(
            uni._nose_polygon(x0[0], x0[1], x0[2]),
            closed=True,
            facecolor=st["nose"],
            edgecolor=st["edge"],
            lw=1.0,
            zorder=5,
        )
        ax.add_patch(body)
        ax.add_patch(nose)
        patches[key] = (body, nose)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-0.85, 0.85)
    ax.grid(True, alpha=0.3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="upper right", fontsize=8)

    x_mpc = x0.copy()
    x_lqr = x0.copy()
    xy_mpc_hist = [x_mpc[:2].copy()]
    xy_lqr_hist = [x_lqr[:2].copy()]
    frames: list[Image.Image] = []

    def grab() -> None:
        mpc_xy = np.asarray(xy_mpc_hist)
        lqr_xy = np.asarray(xy_lqr_hist)
        xy_mpc_ln.set_data(mpc_xy[:, 0], mpc_xy[:, 1])
        xy_lqr_ln.set_data(lqr_xy[:, 0], lqr_xy[:, 1])
        body_m, nose_m = patches["mpc"]
        body_l, nose_l = patches["lqr"]
        body_m.set_xy(uni._car_polygon(float(x_mpc[0]), float(x_mpc[1]), float(x_mpc[2])))
        nose_m.set_xy(uni._nose_polygon(float(x_mpc[0]), float(x_mpc[1]), float(x_mpc[2])))
        body_l.set_xy(uni._car_polygon(float(x_lqr[0]), float(x_lqr[1]), float(x_lqr[2])))
        nose_l.set_xy(uni._nose_polygon(float(x_lqr[0]), float(x_lqr[1]), float(x_lqr[2])))
        frames.append(_fig_to_pil(fig))

    grab()
    for k in range(n_steps):
        x_r, u_r = X_ref[k], U_ref[k]
        Ad, Bd = uni._unicycle_linearize(float(x_r[2]), float(u_r[0]), uni.DT)
        x_lqr = plant.step(x_lqr, uni._control_step("lqr", x_lqr, x_r, u_r, Ad, Bd))
        x_mpc = plant.step(x_mpc, uni._control_step("mpc", x_mpc, x_r, u_r, Ad, Bd))
        xy_mpc_hist.append(x_mpc[:2].copy())
        xy_lqr_hist.append(x_lqr[:2].copy())
        if k % FRAME_EVERY == 0 or k == n_steps - 1:
            grab()

    _save_gif(frames, OUT_DIR / "readme_unicycle_compare.gif")
    plt.close(fig)


def main() -> int:
    print("Rendering README GIFs (animation only)…")
    gif_cartpole()
    gif_double_cartpole()
    gif_unicycle_compare()
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
