#!/usr/bin/env python3
"""Figure-8 tracking with linear MPC and/or discrete LQR (Matplotlib, no MuJoCo).

Usage
-----
  python tutorials/unicycle_figure8.py mpc
  python tutorials/unicycle_figure8.py lqr
  python tutorials/unicycle_figure8.py compare
  python tutorials/unicycle_figure8.py compare --headless

Plant: planar unicycle ``[x, y, θ]`` with inputs ``[v, ω]``.
Both controllers re-linearize about the reference each step (LTV):

  LQR:  δu = -K e,   u = clip(u_ref + δu)
  MPC:  finite-horizon QP on e with the same Q, R and explicit u bounds

``θ_ref`` is drawn once (static); measured heading(s) update in realtime.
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
from control_planning.systems.diff_drive import DiffDriveKinematics
from control_planning.utils.paths import ensure_repo_on_path
from control_planning.utils.seed import set_seed

ensure_repo_on_path()
FIG_DIR = REPO / "docs" / "images"
FIG_DIR.mkdir(parents=True, exist_ok=True)

METHODS = ("mpc", "lqr", "compare")

# Shared design parameters.
DT = 0.05
N_HORIZON = 18
Q = np.diag([30.0, 30.0, 8.0])
R = np.diag([0.15, 0.06])
V_MIN, V_MAX = 0.05, 0.55
W_MIN, W_MAX = -1.4, 1.4

_STYLE = {
    "mpc": dict(color="#2a6fbb", edge="#0b2a4a", nose="#6aa8e8", label="MPC", c="C0"),
    "lqr": dict(color="#d4781c", edge="#5a2a0a", nose="#f0a85a", label="LQR", c="C1"),
}


def _wrap(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def figure8_trajectory(
    a: float = 0.9,
    v_nom: float = 0.35,
    dt: float = DT,
    n_loops: float = 1.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lemniscate of Gerono: ``x=a sin(φ), y=a sin(φ)cos(φ)``."""
    phi = np.linspace(0.0, n_loops * 2.0 * np.pi, 4000)
    x = a * np.sin(phi)
    y = a * np.sin(phi) * np.cos(phi)
    dx = np.gradient(x, phi)
    dy = np.gradient(y, phi)
    ds_dphi = np.hypot(dx, dy)
    s = np.concatenate([[0.0], np.cumsum(0.5 * (ds_dphi[1:] + ds_dphi[:-1]) * np.diff(phi))])
    total = float(s[-1])
    n = int(np.ceil(total / (v_nom * dt))) + 1
    s_query = np.linspace(0.0, total, n)
    x_r = np.interp(s_query, s, x)
    y_r = np.interp(s_query, s, y)
    th_unwrapped = np.unwrap(np.arctan2(np.gradient(y_r, s_query), np.gradient(x_r, s_query)))
    v_r = np.clip(np.gradient(s_query, dt), 0.05, v_nom * 1.15)
    w_r = np.clip(np.gradient(th_unwrapped, dt), -1.5, 1.5)
    X = np.column_stack([x_r, y_r, np.asarray([_wrap(t) for t in th_unwrapped])])
    U = np.column_stack([v_r, w_r])
    U[-1] = U[-2]
    return np.arange(n) * dt, X, U


def _unicycle_linearize(theta: float, v: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    c, s = np.cos(theta), np.sin(theta)
    A = np.array([[0.0, 0.0, -v * s], [0.0, 0.0, v * c], [0.0, 0.0, 0.0]])
    B = np.array([[c, 0.0], [s, 0.0], [0.0, 1.0]])
    return np.eye(3) + A * dt, B * dt


def _car_polygon(x: float, y: float, theta: float, length: float = 0.20, width: float = 0.11) -> np.ndarray:
    hx, hy = 0.5 * length, 0.5 * width
    corners = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy], [-hx, -hy]])
    c, s = np.cos(theta), np.sin(theta)
    return corners @ np.array([[c, -s], [s, c]]).T + np.array([x, y])


def _nose_polygon(x: float, y: float, theta: float, length: float = 0.20, width: float = 0.11) -> np.ndarray:
    hx, hy = 0.5 * length, 0.5 * width
    tip = 0.10
    nose = np.array([[hx, 0.0], [hx + tip, 0.55 * hy], [hx + tip, -0.55 * hy], [hx, 0.0]])
    c, s = np.cos(theta), np.sin(theta)
    return nose @ np.array([[c, -s], [s, c]]).T + np.array([x, y])


def _tracking_error(xy: np.ndarray, X_ref: np.ndarray) -> np.ndarray:
    n = min(len(xy), len(X_ref))
    return np.linalg.norm(xy[:n] - X_ref[:n, :2], axis=1)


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
            print("No GUI matplotlib backend found; falling back to Agg (no live window).")
        else:
            print(f"Matplotlib backend: {chosen}")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    return plt, Polygon


def _initial_state(X_ref: np.ndarray) -> np.ndarray:
    x0 = X_ref[0].copy()
    x0[0] -= 0.25
    x0[1] += 0.18
    x0[2] = _wrap(float(x0[2]) - 0.55)
    return x0


def _control_step(
    mode: str,
    x: np.ndarray,
    x_r: np.ndarray,
    u_r: np.ndarray,
    Ad: np.ndarray,
    Bd: np.ndarray,
) -> np.ndarray:
    """Return ``[v, ω]`` for one LTV step (``mode`` is ``mpc`` or ``lqr``)."""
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


def run_single(mode: str, headless: bool) -> None:
    assert mode in {"mpc", "lqr"}
    plt, Polygon = _setup_matplotlib(headless)
    style = _STYLE[mode]

    plant = DiffDriveKinematics(dt=DT)
    t_ref, X_ref, U_ref = figure8_trajectory()
    n_steps = len(t_ref) - 1
    x0 = _initial_state(X_ref)

    fig, (ax_xy, ax_yaw) = plt.subplots(1, 2, figsize=(12, 5.2))
    fig.suptitle(f"Figure-8 tracking — {style['label']} (unicycle LTV)")

    ax_xy.plot(X_ref[:, 0], X_ref[:, 1], "k--", lw=1.6, label="ref", zorder=1)
    (xy_ln,) = ax_xy.plot([], [], f"{style['c']}-", lw=2.0, label=style["label"], zorder=2)
    body = Polygon(
        _car_polygon(x0[0], x0[1], x0[2]),
        closed=True,
        facecolor=style["color"],
        edgecolor=style["edge"],
        lw=1.4,
        zorder=4,
    )
    nose = Polygon(
        _nose_polygon(x0[0], x0[1], x0[2]),
        closed=True,
        facecolor=style["nose"],
        edgecolor=style["edge"],
        lw=1.0,
        zorder=5,
    )
    ax_xy.add_patch(body)
    ax_xy.add_patch(nose)
    ax_xy.set_aspect("equal", adjustable="box")
    ax_xy.set_xlabel("x (m)")
    ax_xy.set_ylabel("y (m)")
    ax_xy.set_xlim(-1.35, 1.35)
    ax_xy.set_ylim(-0.85, 0.85)
    ax_xy.grid(True, alpha=0.3)
    ax_xy.legend(loc="upper right")

    th_ref_plot = np.unwrap(X_ref[:, 2])
    ax_yaw.plot(t_ref, th_ref_plot, "k--", lw=1.5, label="θ_ref")
    (yaw_ln,) = ax_yaw.plot([], [], f"{style['c']}-", lw=2.0, label="θ")
    ax_yaw.set_xlabel("time (s)")
    ax_yaw.set_ylabel("heading (rad)")
    ax_yaw.set_xlim(0.0, float(t_ref[-1]))
    pad = 0.5
    ax_yaw.set_ylim(float(th_ref_plot.min() - pad), float(th_ref_plot.max() + pad))
    ax_yaw.grid(True, alpha=0.3)
    ax_yaw.legend(loc="upper right")

    if not headless:
        plt.ion()
        fig.show()
        fig.canvas.draw()
        fig.canvas.flush_events()

    x = x0.copy()
    t_hist = [0.0]
    xy_hist = [x[:2].copy()]
    yaw_hist = [float(x[2])]
    yaw_u = float(x[2])

    def redraw() -> None:
        xs = np.asarray(xy_hist)
        xy_ln.set_data(xs[:, 0], xs[:, 1])
        body.set_xy(_car_polygon(float(x[0]), float(x[1]), float(x[2])))
        nose.set_xy(_nose_polygon(float(x[0]), float(x[1]), float(x[2])))
        yaw_ln.set_data(t_hist, yaw_hist)
        fig.canvas.draw_idle()
        if not headless:
            fig.canvas.flush_events()
            plt.pause(0.001)

    redraw()
    print(f"Figure-8 {mode.upper()} — {n_steps} steps, N={N_HORIZON}, dt={DT}")

    for k in range(n_steps):
        step_start = time.time()
        x_r, u_r = X_ref[k], U_ref[k]
        Ad, Bd = _unicycle_linearize(float(x_r[2]), float(u_r[0]), DT)
        x = plant.step(x, _control_step(mode, x, x_r, u_r, Ad, Bd))

        t_hist.append(float((k + 1) * DT))
        xy_hist.append(x[:2].copy())
        yaw_u += _wrap(float(x[2]) - yaw_u)
        yaw_hist.append(yaw_u)

        if k % 2 == 0 or k == n_steps - 1:
            redraw()
        if not headless:
            elapsed = time.time() - step_start
            if elapsed < DT:
                time.sleep(DT - elapsed)

    err = _tracking_error(np.asarray(xy_hist), X_ref)
    out = FIG_DIR / f"unicycle_{mode}_figure8.png"
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)
    print(f"{mode.upper()} mean |xy|={err.mean():.3f} m  final={err[-1]:.3f}  max={err.max():.3f}")
    if not headless:
        print("Close the figure window to finish.")
        plt.ioff()
        plt.show()
    else:
        plt.close(fig)


def run_compare(headless: bool) -> None:
    plt, Polygon = _setup_matplotlib(headless)

    plant = DiffDriveKinematics(dt=DT)
    t_ref, X_ref, U_ref = figure8_trajectory()
    n_steps = len(t_ref) - 1
    x0 = _initial_state(X_ref)

    fig, (ax_xy, ax_yaw) = plt.subplots(1, 2, figsize=(12, 5.2))
    fig.suptitle("Figure-8 tracking — linear MPC vs discrete LQR (same Q, R, LTV model)")

    ax_xy.plot(X_ref[:, 0], X_ref[:, 1], "k--", lw=1.6, label="ref", zorder=1)
    (xy_mpc_ln,) = ax_xy.plot([], [], "C0-", lw=2.0, label="MPC", zorder=2)
    (xy_lqr_ln,) = ax_xy.plot([], [], "C1-", lw=2.0, label="LQR", zorder=2)

    patches = {}
    for key in ("mpc", "lqr"):
        st = _STYLE[key]
        body = Polygon(
            _car_polygon(x0[0], x0[1], x0[2]),
            closed=True,
            facecolor=st["color"],
            edgecolor=st["edge"],
            lw=1.4,
            zorder=4,
            alpha=0.95,
        )
        nose = Polygon(
            _nose_polygon(x0[0], x0[1], x0[2]),
            closed=True,
            facecolor=st["nose"],
            edgecolor=st["edge"],
            lw=1.0,
            zorder=5,
        )
        ax_xy.add_patch(body)
        ax_xy.add_patch(nose)
        patches[key] = (body, nose)

    ax_xy.set_aspect("equal", adjustable="box")
    ax_xy.set_xlabel("x (m)")
    ax_xy.set_ylabel("y (m)")
    ax_xy.set_xlim(-1.35, 1.35)
    ax_xy.set_ylim(-0.85, 0.85)
    ax_xy.grid(True, alpha=0.3)
    ax_xy.legend(loc="upper right")

    th_ref_plot = np.unwrap(X_ref[:, 2])
    ax_yaw.plot(t_ref, th_ref_plot, "k--", lw=1.5, label="θ_ref")
    (yaw_mpc_ln,) = ax_yaw.plot([], [], "C0-", lw=2.0, label="θ MPC")
    (yaw_lqr_ln,) = ax_yaw.plot([], [], "C1-", lw=2.0, label="θ LQR")
    ax_yaw.set_xlabel("time (s)")
    ax_yaw.set_ylabel("heading (rad)")
    ax_yaw.set_xlim(0.0, float(t_ref[-1]))
    pad = 0.5
    ax_yaw.set_ylim(float(th_ref_plot.min() - pad), float(th_ref_plot.max() + pad))
    ax_yaw.grid(True, alpha=0.3)
    ax_yaw.legend(loc="upper right")

    if not headless:
        plt.ion()
        fig.show()
        fig.canvas.draw()
        fig.canvas.flush_events()

    x_mpc = x0.copy()
    x_lqr = x0.copy()
    t_hist = [0.0]
    xy_mpc_hist = [x_mpc[:2].copy()]
    xy_lqr_hist = [x_lqr[:2].copy()]
    yaw_mpc_hist = [float(x_mpc[2])]
    yaw_lqr_hist = [float(x_lqr[2])]
    yaw_mpc_u = float(x_mpc[2])
    yaw_lqr_u = float(x_lqr[2])

    def redraw() -> None:
        mpc_xy = np.asarray(xy_mpc_hist)
        lqr_xy = np.asarray(xy_lqr_hist)
        xy_mpc_ln.set_data(mpc_xy[:, 0], mpc_xy[:, 1])
        xy_lqr_ln.set_data(lqr_xy[:, 0], lqr_xy[:, 1])
        body_m, nose_m = patches["mpc"]
        body_l, nose_l = patches["lqr"]
        body_m.set_xy(_car_polygon(float(x_mpc[0]), float(x_mpc[1]), float(x_mpc[2])))
        nose_m.set_xy(_nose_polygon(float(x_mpc[0]), float(x_mpc[1]), float(x_mpc[2])))
        body_l.set_xy(_car_polygon(float(x_lqr[0]), float(x_lqr[1]), float(x_lqr[2])))
        nose_l.set_xy(_nose_polygon(float(x_lqr[0]), float(x_lqr[1]), float(x_lqr[2])))
        yaw_mpc_ln.set_data(t_hist, yaw_mpc_hist)
        yaw_lqr_ln.set_data(t_hist, yaw_lqr_hist)
        fig.canvas.draw_idle()
        if not headless:
            fig.canvas.flush_events()
            plt.pause(0.001)

    redraw()
    print(
        f"Figure-8 compare — {n_steps} steps, N={N_HORIZON}, dt={DT}, "
        f"v∈[{V_MIN},{V_MAX}], ω∈[{W_MIN},{W_MAX}]"
    )

    for k in range(n_steps):
        step_start = time.time()
        x_r, u_r = X_ref[k], U_ref[k]
        Ad, Bd = _unicycle_linearize(float(x_r[2]), float(u_r[0]), DT)
        x_lqr = plant.step(x_lqr, _control_step("lqr", x_lqr, x_r, u_r, Ad, Bd))
        x_mpc = plant.step(x_mpc, _control_step("mpc", x_mpc, x_r, u_r, Ad, Bd))

        t_hist.append(float((k + 1) * DT))
        xy_mpc_hist.append(x_mpc[:2].copy())
        xy_lqr_hist.append(x_lqr[:2].copy())
        yaw_mpc_u += _wrap(float(x_mpc[2]) - yaw_mpc_u)
        yaw_lqr_u += _wrap(float(x_lqr[2]) - yaw_lqr_u)
        yaw_mpc_hist.append(yaw_mpc_u)
        yaw_lqr_hist.append(yaw_lqr_u)

        if k % 2 == 0 or k == n_steps - 1:
            redraw()
        if not headless:
            elapsed = time.time() - step_start
            if elapsed < DT:
                time.sleep(DT - elapsed)

    err_mpc = _tracking_error(np.asarray(xy_mpc_hist), X_ref)
    err_lqr = _tracking_error(np.asarray(xy_lqr_hist), X_ref)
    out = FIG_DIR / "unicycle_compare_figure8.png"
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)
    print(f"MPC  mean |xy|={err_mpc.mean():.3f} m  final={err_mpc[-1]:.3f}  max={err_mpc.max():.3f}")
    print(f"LQR  mean |xy|={err_lqr.mean():.3f} m  final={err_lqr[-1]:.3f}  max={err_lqr.max():.3f}")
    if not headless:
        print("Close the figure window to finish.")
        plt.ioff()
        plt.show()
    else:
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", nargs="?", choices=METHODS, help="mpc | lqr | compare")
    parser.add_argument("--headless", action="store_true", help="no live window")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list or args.method is None:
        print("Available methods:")
        for m in METHODS:
            print(" ", m)
        print("\nExample: python tutorials/unicycle_figure8.py compare")
        if args.list or not sys.stdin.isatty():
            return 0
        choice = input("Method> ").strip().lower()
        if choice not in METHODS:
            print("unknown method")
            return 1
        args.method = choice
    set_seed(0)
    print(f"Car figure-8: {args.method} [{'headless' if args.headless else 'live-plot'}]")
    if args.method == "compare":
        run_compare(args.headless)
    else:
        run_single(args.method, args.headless)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
