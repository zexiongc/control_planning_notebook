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
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
from PIL import Image

from control_planning.controllers.lqr import discrete_lqr
from control_planning.systems.altitude import AltitudePlant
from control_planning.systems.cartpole import CartPole
from control_planning.systems.diff_drive import DiffDriveKinematics
from control_planning.utils.paths import ensure_repo_on_path
from control_planning.utils.seed import set_seed

import cartpole_nmpc as nmpc
import double_cartpole_ilqr as dcp
import hovercraft_kinodynamic_rrt as hov
import plan_track_unicycle as ptu
import planning_2d as plan
import unicycle_figure8 as uni
import unicycle_trajopt as uto

from control_planning.planners import astar, rrt_connect, rrt_star
from control_planning.planners.kinodynamic_rrt import kinodynamic_rrt
from control_planning.systems.hovercraft import Hovercraft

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


def gif_altitude_pid() -> None:
    set_seed(0)
    plant = AltitudePlant()
    mass, g, dt = plant.mass, plant.gravity, plant.dt
    Kp, Ki, Kd = 8.0, 1.0, 4.0
    z_ref = 1.5
    z, zd = 0.8, 0.0
    i_err = 0.0
    i_max = 1.0
    n_steps = int(round(6.0 / dt))

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    fig.suptitle("Altitude PID", fontsize=12)
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(0.0, 2.4)
    ax.set_aspect("equal")
    ax.axhline(0.0, color="0.55", lw=1.0)
    ax.axhline(z_ref, color="#c44536", ls="--", lw=1.3, alpha=0.75)
    ax.grid(True, alpha=0.25)
    ax.set_xticks([])
    ax.set_yticks([])

    body_w, body_h = 0.30, 0.06
    body = FancyBboxPatch(
        (-body_w / 2, z - body_h / 2),
        body_w,
        body_h,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        facecolor="#3d5a80",
        edgecolor="#1b2838",
        lw=1.4,
        zorder=3,
    )
    ax.add_patch(body)
    rotor_l = Circle((-0.18, z + 0.04), 0.07, facecolor="0.25", edgecolor="#1b2838", lw=1.0, alpha=0.7, zorder=4)
    rotor_r = Circle((0.18, z + 0.04), 0.07, facecolor="0.25", edgecolor="#1b2838", lw=1.0, alpha=0.7, zorder=4)
    ax.add_patch(rotor_l)
    ax.add_patch(rotor_r)

    frames: list[Image.Image] = []

    def grab() -> None:
        body.set_y(z - body_h / 2)
        rotor_l.center = (-0.18, z + 0.04)
        rotor_r.center = (0.18, z + 0.04)
        frames.append(_fig_to_pil(fig))

    grab()
    for k in range(n_steps):
        e = z_ref - z
        if abs(e) < 0.35:
            i_err = float(np.clip(i_err + e * dt, -i_max, i_max))
        t = float(np.clip(mass * g + Kp * e + Ki * i_err - Kd * zd, 0.0, plant.t_max))
        z, zd = plant.step(z, zd, t)
        if k % FRAME_EVERY == 0 or k == n_steps - 1:
            grab()

    _save_gif(frames, OUT_DIR / "readme_altitude_pid.gif")
    plt.close(fig)


def gif_cartpole() -> None:
    set_seed(0)
    plant = CartPole()
    Ad, Bd = plant.discrete_linearize()
    K, _ = discrete_lqr(Ad, Bd, np.diag([1.0, 25.0, 0.5, 1.0]), np.array([[0.05]]))
    theta0 = 0.15
    n_steps = int(round(4.0 / plant.dt))
    state = np.array([0.0, theta0, 0.0, 0.0])
    L = plant.length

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

    frames: list[Image.Image] = []

    def grab() -> None:
        x, theta = float(state[0]), float(state[1])
        cart, tip = plant.tip_positions(x, theta)
        cart_patch.set_x(cart[0] - cart_w / 2)
        rod_ln.set_data([cart[0], tip[0]], [cart[1], tip[1]])
        tip_sc.set_data([tip[0]], [tip[1]])
        cx = float(np.clip(x, -0.8, 0.8))
        ax.set_xlim(cx - 1.4, cx + 1.4)
        frames.append(_fig_to_pil(fig))

    grab()
    for k in range(n_steps):
        u = float(np.clip((-K @ state).ravel()[0], -plant.u_max, plant.u_max))
        state = plant.step(state, u)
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


def gif_planning_astar() -> None:
    set_seed(0)
    from matplotlib.patches import Rectangle

    world = plan.make_world()
    result = astar(world, tuple(plan.START), tuple(plan.GOAL))
    explored = result.explored_xy

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    fig.suptitle("A*", fontsize=12)
    plan._draw_world(ax, Rectangle)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    (explored_sc,) = ax.plot([], [], ".", color=plan.COLORS["explored"], ms=2.5, alpha=0.75, zorder=3)
    (path_ln,) = ax.plot([], [], "-", color=plan.COLORS["path"], lw=2.4, zorder=5)
    # Drop legend for compact GIF.
    leg = ax.get_legend()
    if leg is not None:
        leg.remove()

    frames: list[Image.Image] = []
    n = len(explored)
    stride = max(1, n // 50)
    for k in list(range(0, n, stride)) + [n]:
        pts = explored[:k]
        if len(pts):
            explored_sc.set_data(pts[:, 0], pts[:, 1])
        if k >= n and result.success:
            path_ln.set_data(result.path_xy[:, 0], result.path_xy[:, 1])
        frames.append(_fig_to_pil(fig))

    _save_gif(frames, OUT_DIR / "readme_planning_astar.gif")
    plt.close(fig)


def gif_cartpole_nmpc() -> None:
    set_seed(0)
    plant = CartPole(dt=nmpc.DT, u_max=nmpc.U_MAX)
    Ad0, Bd0 = plant.discrete_linearize()
    K, _ = discrete_lqr(Ad0, Bd0, nmpc.Q, nmpc.R)
    n_steps = int(round(4.0 / nmpc.DT))
    x_mpc = np.array([0.0, nmpc.THETA0, 0.0, 0.0])
    x_lqr = x_mpc.copy()
    u_warm = None
    L = plant.length

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    fig.suptitle("Cart-pole: NMPC vs LQR", fontsize=12)
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-0.3, L + 0.3)
    ax.set_aspect("equal")
    ax.axhline(0.0, color="0.55", lw=1.0)
    ax.grid(True, alpha=0.25)
    ax.plot([0.0, 0.0], [0.0, L], "k--", lw=1.1, alpha=0.35)
    ax.set_xticks([])
    ax.set_yticks([])

    cart_w, cart_h = 0.28, 0.12
    cart_m = FancyBboxPatch(
        (-cart_w / 2, -cart_h),
        cart_w,
        cart_h,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#2a6fbb",
        edgecolor="#0b2a4a",
        lw=1.3,
        zorder=3,
    )
    cart_l = FancyBboxPatch(
        (-cart_w / 2, -cart_h),
        cart_w,
        cart_h,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#d4781c",
        edgecolor="#5a2a0a",
        lw=1.3,
        zorder=3,
        alpha=0.85,
    )
    ax.add_patch(cart_m)
    ax.add_patch(cart_l)
    (rod_m,) = ax.plot([], [], "-", color="#2a6fbb", lw=3.0, solid_capstyle="round", zorder=4, label="NMPC")
    (rod_l,) = ax.plot([], [], "-", color="#d4781c", lw=3.0, solid_capstyle="round", zorder=4, label="LQR")
    (tip_m,) = ax.plot([], [], "o", color="#2a6fbb", ms=5, zorder=5)
    (tip_l,) = ax.plot([], [], "o", color="#d4781c", ms=5, zorder=5)
    ax.legend(loc="upper right", fontsize=8)

    frames: list[Image.Image] = []

    def grab() -> None:
        cm, tm = plant.tip_positions(float(x_mpc[0]), float(x_mpc[1]))
        cl, tl = plant.tip_positions(float(x_lqr[0]), float(x_lqr[1]))
        cart_m.set_x(cm[0] - cart_w / 2)
        cart_l.set_x(cl[0] - cart_w / 2)
        rod_m.set_data([cm[0], tm[0]], [cm[1], tm[1]])
        rod_l.set_data([cl[0], tl[0]], [cl[1], tl[1]])
        tip_m.set_data([tm[0]], [tm[1]])
        tip_l.set_data([tl[0]], [tl[1]])
        cx = float(np.clip(0.5 * (x_mpc[0] + x_lqr[0]), -0.8, 0.8))
        ax.set_xlim(cx - 1.6, cx + 1.6)
        frames.append(_fig_to_pil(fig))

    grab()
    for k in range(n_steps):
        u_m, u_warm = nmpc._nmpc_step(plant, x_mpc, u_warm)
        u_l = float(np.clip((-K @ x_lqr).ravel()[0], -nmpc.U_MAX, nmpc.U_MAX))
        x_mpc = plant.step(x_mpc, u_m)
        x_lqr = plant.step(x_lqr, u_l)
        if k % FRAME_EVERY == 0 or k == n_steps - 1:
            grab()

    _save_gif(frames, OUT_DIR / "readme_cartpole_nmpc.gif")
    plt.close(fig)


def gif_plan_track_unicycle() -> None:
    set_seed(0)
    from matplotlib.patches import Polygon, Rectangle

    res, t_ref, X_ref, U_ref = ptu.plan_reference()
    plant = DiffDriveKinematics(dt=ptu.DT)
    n_steps = len(t_ref) - 1
    x0 = X_ref[0].copy()
    x0[0] -= 0.15
    x0[1] += 0.12
    x0[2] = ptu._wrap(float(x0[2]) - 0.35)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    fig.suptitle("Plan→track: A* + unicycle", fontsize=12)
    ptu._draw_map(ax, Rectangle)
    ax.plot(res.path_xy[:, 0], res.path_xy[:, 1], "k--", lw=1.3, alpha=0.65, zorder=3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    leg = ax.get_legend()
    if leg is not None:
        leg.remove()

    modes = ("lqr", "mpc")
    tracks = {}
    for mode in modes:
        st = ptu._STYLE[mode]
        (ln,) = ax.plot([], [], "-", color=st["color"], lw=2.0, zorder=4, label=st["label"])
        body = Polygon(
            ptu._car_polygon(x0[0], x0[1], x0[2]),
            closed=True,
            facecolor=st["color"],
            edgecolor=st["edge"],
            lw=1.2,
            zorder=5,
            alpha=0.95,
        )
        nose = Polygon(
            ptu._nose_polygon(x0[0], x0[1], x0[2]),
            closed=True,
            facecolor=st["nose"],
            edgecolor=st["edge"],
            lw=1.0,
            zorder=6,
        )
        ax.add_patch(body)
        ax.add_patch(nose)
        tracks[mode] = dict(x=x0.copy(), xy=[x0[:2].copy()], ln=ln, body=body, nose=nose)
    ax.legend(loc="upper right", fontsize=8)

    frames: list[Image.Image] = []

    def grab() -> None:
        for mode in modes:
            tr = tracks[mode]
            xy = np.asarray(tr["xy"])
            tr["ln"].set_data(xy[:, 0], xy[:, 1])
            tr["body"].set_xy(ptu._car_polygon(float(tr["x"][0]), float(tr["x"][1]), float(tr["x"][2])))
            tr["nose"].set_xy(ptu._nose_polygon(float(tr["x"][0]), float(tr["x"][1]), float(tr["x"][2])))
        frames.append(_fig_to_pil(fig))

    grab()
    for k in range(n_steps):
        x_r, u_r = X_ref[k], U_ref[k]
        Ad, Bd = ptu._unicycle_linearize(float(x_r[2]), float(u_r[0]), ptu.DT)
        for mode in modes:
            tr = tracks[mode]
            tr["x"] = plant.step(tr["x"], ptu._control_step(mode, tr["x"], x_r, u_r, Ad, Bd))
            tr["xy"].append(tr["x"][:2].copy())
        if k % FRAME_EVERY == 0 or k == n_steps - 1:
            grab()

    _save_gif(frames, OUT_DIR / "readme_plan_track_unicycle.gif")
    plt.close(fig)


def gif_unicycle_trajopt() -> None:
    set_seed(0)
    from matplotlib.patches import Circle, Polygon

    plant = DiffDriveKinematics(dt=uto.DT)
    u0 = uto.warm_start(plant)
    xs_i, _, _ = uto.solve_ilqr(plant, u0)
    xs_m, _, _ = uto.solve_mppi(plant, u0)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    fig.suptitle("Trajopt: iLQR vs MPPI", fontsize=12)
    uto._draw_world(ax, Circle)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    leg = ax.get_legend()
    if leg is not None:
        leg.remove()

    cars = {}
    for mode, xs in (("ilqr", xs_i), ("mppi", xs_m)):
        st = uto._STYLE[mode]
        (ln,) = ax.plot([], [], "-", color=st["color"], lw=2.0, zorder=4, label=st["label"])
        body = Polygon(
            uto._car_polygon(xs[0, 0], xs[0, 1], xs[0, 2]),
            closed=True,
            facecolor=st["color"],
            edgecolor=st["edge"],
            lw=1.2,
            zorder=5,
            alpha=0.95,
        )
        nose = Polygon(
            uto._nose_polygon(xs[0, 0], xs[0, 1], xs[0, 2]),
            closed=True,
            facecolor=st["nose"],
            edgecolor=st["edge"],
            lw=1.0,
            zorder=6,
        )
        ax.add_patch(body)
        ax.add_patch(nose)
        cars[mode] = dict(xs=xs, ln=ln, body=body, nose=nose)
    ax.legend(loc="upper left", fontsize=8)

    frames: list[Image.Image] = []
    max_T = max(len(xs_i), len(xs_m))
    for k in range(0, max_T, FRAME_EVERY):
        for mode, car in cars.items():
            xs = car["xs"]
            i = min(k, len(xs) - 1)
            car["ln"].set_data(xs[: i + 1, 0], xs[: i + 1, 1])
            car["body"].set_xy(uto._car_polygon(float(xs[i, 0]), float(xs[i, 1]), float(xs[i, 2])))
            car["nose"].set_xy(uto._nose_polygon(float(xs[i, 0]), float(xs[i, 1]), float(xs[i, 2])))
        frames.append(_fig_to_pil(fig))

    _save_gif(frames, OUT_DIR / "readme_unicycle_trajopt.gif")
    plt.close(fig)


def gif_planning_rrt_star() -> None:
    set_seed(0)
    from matplotlib.patches import Rectangle

    world = plan.make_world()

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    fig.suptitle("RRT*", fontsize=12)
    plan._draw_world(ax, Rectangle)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    tree_ln = ax.plot([], [], "-", color=plan.COLORS["tree_a"], lw=0.8, alpha=0.85, zorder=3)[0]
    (path_ln,) = ax.plot([], [], "-", color=plan.COLORS["path"], lw=2.4, zorder=5)
    leg = ax.get_legend()
    if leg is not None:
        leg.remove()

    def edges_to_lines(edges):
        xs, ys = [], []
        for a, b in edges:
            xs.extend([a[0], b[0], np.nan])
            ys.extend([a[1], b[1], np.nan])
        return xs, ys

    snapshots: list[tuple] = []

    def on_progress(edges_a, edges_b, path):
        snapshots.append((list(edges_a), None if path is None else path.copy()))

    result = rrt_star(
        world,
        plan.START,
        plan.GOAL,
        step=0.22,
        max_iter=3500,
        seed=1,
        on_progress=on_progress,
        progress_every=8,
    )

    frames: list[Image.Image] = []
    stride = max(1, len(snapshots) // 55) if snapshots else 1
    for ea, path in snapshots[::stride]:
        xs, ys = edges_to_lines(ea)
        tree_ln.set_data(xs, ys)
        if path is not None and len(path):
            path_ln.set_data(path[:, 0], path[:, 1])
        frames.append(_fig_to_pil(fig))
    if result.success:
        path_ln.set_data(result.path[:, 0], result.path[:, 1])
        frames.append(_fig_to_pil(fig))

    _save_gif(frames, OUT_DIR / "readme_planning_rrt_star.gif")
    plt.close(fig)


def gif_planning_rrt_connect() -> None:
    set_seed(0)
    from matplotlib.patches import Rectangle

    world = plan.make_world()

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    fig.suptitle("RRT-Connect", fontsize=12)
    plan._draw_world(ax, Rectangle)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    tree_a_ln = ax.plot([], [], "-", color=plan.COLORS["tree_a"], lw=0.8, alpha=0.85, zorder=3)[0]
    tree_b_ln = ax.plot([], [], "-", color=plan.COLORS["tree_b"], lw=0.8, alpha=0.85, zorder=3)[0]
    (path_ln,) = ax.plot([], [], "-", color=plan.COLORS["path"], lw=2.4, zorder=5)
    leg = ax.get_legend()
    if leg is not None:
        leg.remove()

    def edges_to_lines(edges):
        xs, ys = [], []
        for a, b in edges:
            xs.extend([a[0], b[0], np.nan])
            ys.extend([a[1], b[1], np.nan])
        return xs, ys

    snapshots: list[tuple] = []

    def on_progress(edges_a, edges_b, path):
        snapshots.append(
            (list(edges_a), list(edges_b) if edges_b else [], None if path is None else path.copy())
        )

    result = rrt_connect(
        world,
        plan.START,
        plan.GOAL,
        step=0.22,
        max_iter=3000,
        seed=1,
        on_progress=on_progress,
        progress_every=1,
    )

    frames: list[Image.Image] = []
    stride = max(1, len(snapshots) // 55) if snapshots else 1
    for fr in snapshots[::stride]:
        ea, eb, path = fr
        xs, ys = edges_to_lines(ea)
        tree_a_ln.set_data(xs, ys)
        xs2, ys2 = edges_to_lines(eb)
        tree_b_ln.set_data(xs2, ys2)
        if path is not None and len(path):
            path_ln.set_data(path[:, 0], path[:, 1])
        frames.append(_fig_to_pil(fig))
    if result.success:
        path_ln.set_data(result.path[:, 0], result.path[:, 1])
        frames.append(_fig_to_pil(fig))

    _save_gif(frames, OUT_DIR / "readme_planning_rrt_connect.gif")
    plt.close(fig)


def gif_hovercraft_kinodynamic_rrt() -> None:
    set_seed(0)
    from matplotlib.patches import Circle, Polygon, Rectangle

    plant = Hovercraft(dt=0.05, radius=0.32)
    snapshots: list = []

    def on_progress(edges, path_xy):
        snapshots.append((list(edges), None if path_xy is None else np.asarray(path_xy)))

    result = kinodynamic_rrt(
        plant,
        hov.MAZE,
        max_iter=8000,
        goal_bias=0.15,
        seg_time=(0.35, 1.0),
        goal_vel=0.5,
        seed=0,
        on_progress=on_progress,
        progress_every=8,
    )

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    fig.suptitle("Hovercraft kinodynamic RRT", fontsize=12)
    hov._draw_maze(ax, Rectangle, Circle)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    (tree_ln,) = ax.plot([], [], "-", color="#5b9bd5", lw=0.6, alpha=0.55, zorder=3)
    (path_ln,) = ax.plot([], [], "-", color="#2e8b57", lw=2.2, zorder=4)
    craft = Polygon(
        hov._craft_polygon(hov.MAZE.start[0], hov.MAZE.start[1], hov.MAZE.start[2]),
        closed=True,
        facecolor="#3498db",
        edgecolor="#1a5276",
        lw=1.2,
        zorder=6,
        alpha=0.95,
    )
    ax.add_patch(craft)
    leg = ax.get_legend()
    if leg is not None:
        leg.remove()

    frames: list[Image.Image] = []
    stride = max(1, len(snapshots) // 40) if snapshots else 1
    for edges, path_xy in snapshots[::stride]:
        xs, ys = hov._edges_xy(edges)
        tree_ln.set_data(xs, ys)
        if path_xy is not None and len(path_xy):
            path_ln.set_data(path_xy[:, 0], path_xy[:, 1])
        frames.append(_fig_to_pil(fig))

    if result.success:
        ps = result.path_states
        xs, ys = hov._edges_xy(result.edges)
        tree_ln.set_data(xs, ys)
        step = max(1, len(ps) // 45)
        for k in range(0, len(ps), step):
            s = ps[k]
            path_ln.set_data(ps[: k + 1, 0], ps[: k + 1, 1])
            craft.set_xy(hov._craft_polygon(float(s[0]), float(s[1]), float(s[2])))
            frames.append(_fig_to_pil(fig))
        craft.set_xy(hov._craft_polygon(float(ps[-1, 0]), float(ps[-1, 1]), float(ps[-1, 2])))
        path_ln.set_data(ps[:, 0], ps[:, 1])
        frames.append(_fig_to_pil(fig))

    _save_gif(frames, OUT_DIR / "readme_hovercraft_kinodynamic_rrt.gif")
    plt.close(fig)


def main() -> int:
    print("Rendering README GIFs (animation only)…")
    gif_altitude_pid()
    gif_cartpole()
    gif_cartpole_nmpc()
    gif_double_cartpole()
    gif_unicycle_compare()
    gif_unicycle_trajopt()
    gif_planning_astar()
    gif_planning_rrt_star()
    gif_planning_rrt_connect()
    gif_hovercraft_kinodynamic_rrt()
    gif_plan_track_unicycle()
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
