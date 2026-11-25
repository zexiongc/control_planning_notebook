#!/usr/bin/env python3
"""Double cart-pole swing-up with iLQR + upright LQR hold (Matplotlib).

Usage
-----
  python tutorials/double_cartpole_ilqr.py
  python tutorials/double_cartpole_ilqr.py --headless

Plant: cart + two linked poles (point masses at the rod ends). State

    [x, θ1, θ2, ẋ, θ̇1, θ̇2]

with absolute angles from *upright* (θ = 0 upright, θ = π hanging).
Input ``u`` is horizontal force on the cart.

Pipeline
--------
1. **iLQR** open-loop swing-up from hanging ``(π, π)`` to upright.
2. **Discrete LQR** about the upright equilibrium to hold the balance.
3. Matplotlib stick-figure animation + angle / force plots.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np

from control_planning.controllers.lqr import discrete_lqr
from control_planning.optimizers.ilqr import ILQR
from control_planning.utils.paths import ensure_repo_on_path
from control_planning.utils.seed import set_seed

ensure_repo_on_path()
FIG_DIR = REPO / "docs" / "images"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DT = 0.05
SWING_T = 5.0
HOLD_T = 3.0
N_SWING = int(round(SWING_T / DT))
N_HOLD = int(round(HOLD_T / DT))
U_MAX = 120.0


@dataclass
class DoubleCartPole:
    """Frictionless cart–double-pendulum with point masses at the rod ends.

    Absolute angles from upright vertical; ``y`` positive up. Cart on ``y = 0``.
    EOM form: ``M(q) q̈ + N(q, q̇) = B u`` with ``B = [1, 0, 0]^T``.
    """

    m_cart: float = 1.0
    m1: float = 0.1
    m2: float = 0.1
    l1: float = 0.5
    l2: float = 0.5
    g: float = 9.81
    dt: float = DT
    u_max: float = U_MAX

    def mass_matrix(self, th1: float, th2: float) -> np.ndarray:
        mc, m1, m2, l1, l2 = self.m_cart, self.m1, self.m2, self.l1, self.l2
        c1, c2, c12 = np.cos(th1), np.cos(th2), np.cos(th1 - th2)
        return np.array(
            [
                [mc + m1 + m2, (m1 + m2) * l1 * c1, m2 * l2 * c2],
                [(m1 + m2) * l1 * c1, (m1 + m2) * l1 * l1, m2 * l1 * l2 * c12],
                [m2 * l2 * c2, m2 * l1 * l2 * c12, m2 * l2 * l2],
            ]
        )

    def N(self, th1: float, th2: float, dth1: float, dth2: float) -> np.ndarray:
        """Coriolis / centrifugal / gravity: ``M q̈ + N = B u``."""
        m1, m2, l1, l2, g = self.m1, self.m2, self.l1, self.l2, self.g
        s1, s2, s12 = np.sin(th1), np.sin(th2), np.sin(th1 - th2)
        return np.array(
            [
                -(m1 + m2) * l1 * s1 * dth1**2 - m2 * l2 * s2 * dth2**2,
                -(m1 + m2) * g * l1 * s1 + m2 * l1 * l2 * s12 * dth2**2,
                -m2 * g * l2 * s2 - m2 * l1 * l2 * s12 * dth1**2,
            ]
        )

    def continuous(self, state: np.ndarray, u: float) -> np.ndarray:
        s = np.asarray(state, dtype=float)
        if not np.all(np.isfinite(s)):
            return np.zeros(6)
        # Clip rates so failed iLQR line-search samples cannot overflow RK4.
        th1 = float(s[1])
        th2 = float(s[2])
        dx = float(np.clip(s[3], -40.0, 40.0))
        dth1 = float(np.clip(s[4], -40.0, 40.0))
        dth2 = float(np.clip(s[5], -40.0, 40.0))
        rhs = np.array([float(u), 0.0, 0.0]) - self.N(th1, th2, dth1, dth2)
        try:
            qdd = np.linalg.solve(self.mass_matrix(th1, th2), rhs)
        except np.linalg.LinAlgError:
            return np.zeros(6)
        if not np.all(np.isfinite(qdd)):
            return np.zeros(6)
        return np.array([dx, dth1, dth2, qdd[0], qdd[1], qdd[2]])

    def step(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """RK4 discrete step. ``control`` shape ``(1,)``."""
        u = float(np.clip(np.asarray(control, dtype=float).ravel()[0], -self.u_max, self.u_max))
        dt = self.dt
        s = np.asarray(state, dtype=float)
        k1 = self.continuous(s, u)
        k2 = self.continuous(s + 0.5 * dt * k1, u)
        k3 = self.continuous(s + 0.5 * dt * k2, u)
        k4 = self.continuous(s + dt * k3, u)
        s_next = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if not np.all(np.isfinite(s_next)):
            # Guard FD / failed line-search samples in iLQR.
            return np.array([0.0, np.pi, np.pi, 0.0, 0.0, 0.0])
        return s_next

    def tip_positions(self, x: float, th1: float, th2: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cart = np.array([x, 0.0])
        p1 = cart + np.array([self.l1 * np.sin(th1), self.l1 * np.cos(th1)])
        p2 = p1 + np.array([self.l2 * np.sin(th2), self.l2 * np.cos(th2)])
        return cart, p1, p2


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def _wrap_state_angles(x: np.ndarray) -> np.ndarray:
    y = np.asarray(x, dtype=float).copy()
    y[1] = _wrap(float(y[1]))
    y[2] = _wrap(float(y[2]))
    return y


def _matplotlib_backend(headless: bool) -> str:
    import matplotlib

    if headless:
        matplotlib.use("Agg", force=True)
        return "Agg"
    for backend in ("MacOSX", "QtAgg", "Qt5Agg", "TkAgg"):
        try:
            matplotlib.use(backend, force=True)
            return backend
        except Exception:
            continue
    matplotlib.use("Agg", force=True)
    print("No GUI matplotlib backend found; falling back to Agg.")
    return "Agg"


def solve_swingup(plant: DoubleCartPole) -> tuple[np.ndarray, np.ndarray, list[float]]:
    x0 = np.array([0.0, np.pi, np.pi, 0.0, 0.0, 0.0])
    x_goal = np.zeros(6)

    Q = np.diag([1.0, 1.0, 1.0, 0.1, 0.1, 0.1])
    R = np.array([[0.001]])
    Qf = np.diag([80.0, 500.0, 500.0, 60.0, 120.0, 120.0])

    t = np.arange(N_SWING) * plant.dt
    u_init = (20.0 * np.sin(2.0 * np.pi * t / 1.5)).reshape(N_SWING, 1)

    solver = ILQR(
        f=plant.step,
        n=6,
        m=1,
        N=N_SWING,
        Q=Q,
        R=R,
        Qf=Qf,
        x_goal=x_goal,
        angle_idx=(1, 2),
        max_iter=120,
        tol=1e-5,
        alphas=(1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.01, 0.005, 0.001),
    )
    result = solver.solve(x0, u_init=u_init)
    return result.xs, result.us, result.costs


def upright_lqr_gain(plant: DoubleCartPole) -> np.ndarray:
    """Finite-difference discrete linearization about upright, then DARE LQR."""
    x_eq = np.zeros(6)
    u_eq = np.zeros(1)
    eps = 1e-5
    f0 = plant.step(x_eq, u_eq)
    Ad = np.zeros((6, 6))
    Bd = np.zeros((6, 1))
    for i in range(6):
        e = np.zeros(6)
        e[i] = eps
        Ad[:, i] = (plant.step(x_eq + e, u_eq) - f0) / eps
    e_u = np.array([eps])
    Bd[:, 0] = (plant.step(x_eq, u_eq + e_u) - f0) / eps
    Q = np.diag([5.0, 40.0, 40.0, 1.0, 2.0, 2.0])
    R = np.array([[0.05]])
    K, _ = discrete_lqr(Ad, Bd, Q, R)
    return np.asarray(K, dtype=float)


def simulate_hold(plant: DoubleCartPole, x0: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xs = [np.asarray(x0, dtype=float).copy()]
    us: list[np.ndarray] = []
    x = xs[0]
    for _ in range(N_HOLD):
        e = _wrap_state_angles(x)
        u = np.array([-float((K @ e).ravel()[0])])
        u = np.clip(u, -plant.u_max, plant.u_max)
        x = plant.step(x, u)
        xs.append(x.copy())
        us.append(u.copy())
    return np.asarray(xs), np.asarray(us)


def run(headless: bool) -> None:
    backend = _matplotlib_backend(headless)
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    print(f"Matplotlib backend: {backend}")
    plant = DoubleCartPole(dt=DT, u_max=U_MAX)

    print(f"1) iLQR swing-up  (N={N_SWING}, dt={DT}, T={SWING_T}s)…")
    xs_sw, us_sw, costs = solve_swingup(plant)
    print(f"   cost {costs[0]:.1f} → {costs[-1]:.1f}  ({len(costs) - 1} improvements)")
    print(
        f"   terminal swing: x={xs_sw[-1, 0]:+.3f}  "
        f"θ=({_wrap(xs_sw[-1, 1]):+.3f}, {_wrap(xs_sw[-1, 2]):+.3f})"
    )

    print("2) discrete LQR about upright for hold…")
    K = upright_lqr_gain(plant)
    print("   K:", np.array2string(K.ravel(), precision=3))
    xs_h, us_h = simulate_hold(plant, xs_sw[-1], K)

    # Concatenate (drop duplicate junction state).
    xs = np.vstack([xs_sw, xs_h[1:]])
    us = np.vstack([us_sw, us_h])
    n_total = xs.shape[0] - 1
    t = np.arange(xs.shape[0]) * DT
    t_u = t[:-1]
    t_switch = SWING_T

    th1 = np.array([_wrap(a) for a in xs[:, 1]])
    th2 = np.array([_wrap(a) for a in xs[:, 2]])
    print(
        f"   final hold: x={xs[-1, 0]:+.3f}  "
        f"θ=({th1[-1]:+.3f}, {th2[-1]:+.3f})  |ω|=({abs(xs[-1, 4]):.3f}, {abs(xs[-1, 5]):.3f})"
    )

    fig = plt.figure(figsize=(10.5, 7.2), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.32, wspace=0.28)
    ax_scene = fig.add_subplot(gs[0, :])
    ax_ang = fig.add_subplot(gs[1, 0])
    ax_u = fig.add_subplot(gs[1, 1])
    fig.suptitle("Double cart-pole: iLQR swing-up → LQR hold   (θ = 0 upright)")

    L = plant.l1 + plant.l2
    ax_scene.set_xlim(-2.2, 2.2)
    ax_scene.set_ylim(-L - 0.25, L + 0.35)
    ax_scene.set_aspect("equal")
    ax_scene.set_xlabel("x (m)")
    ax_scene.set_ylabel("y (m)")
    ax_scene.axhline(0.0, color="0.55", lw=1.0, zorder=0)
    ax_scene.grid(True, alpha=0.25)
    ax_scene.plot(
        [0.0, 0.0, 0.0],
        [0.0, plant.l1, plant.l1 + plant.l2],
        "k--",
        lw=1.2,
        alpha=0.35,
        label="upright",
    )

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
    (rod1_ln,) = ax_scene.plot([], [], "-", color="#e07a3d", lw=3.5, solid_capstyle="round", zorder=4)
    (rod2_ln,) = ax_scene.plot([], [], "-", color="#c44536", lw=3.5, solid_capstyle="round", zorder=4)
    (joint_sc,) = ax_scene.plot([], [], "o", color="#1b2838", ms=6, zorder=5)
    (tip_sc,) = ax_scene.plot([], [], "o", color="#c44536", ms=7, zorder=5)
    time_txt = ax_scene.text(
        0.02, 0.96, "", transform=ax_scene.transAxes, va="top", fontsize=10, family="monospace"
    )
    ax_scene.legend(loc="upper right", framealpha=0.9)

    ax_ang.set_title("pole angles")
    ax_ang.set_xlabel("time (s)")
    ax_ang.set_ylabel("θ (rad)")
    ax_ang.set_xlim(0.0, t[-1])
    ax_ang.set_ylim(-np.pi - 0.2, np.pi + 0.2)
    ax_ang.axhline(0.0, color="k", ls="--", lw=1.0, alpha=0.5)
    ax_ang.axvline(t_switch, color="0.4", ls=":", lw=1.2, alpha=0.8)
    ax_ang.grid(True, alpha=0.3)
    ax_ang.plot(t, th1, color="#e07a3d", lw=1.5, alpha=0.3)
    ax_ang.plot(t, th2, color="#c44536", lw=1.5, alpha=0.3)
    (th1_ln,) = ax_ang.plot([], [], color="#e07a3d", lw=2.2, label="θ1")
    (th2_ln,) = ax_ang.plot([], [], color="#c44536", lw=2.2, label="θ2")
    ax_ang.legend(loc="upper right")

    ax_u.set_title("cart force")
    ax_u.set_xlabel("time (s)")
    ax_u.set_ylabel("u (N)")
    ax_u.set_xlim(0.0, t[-1])
    u_lim = float(np.max(np.abs(us))) * 1.1 + 1.0
    ax_u.set_ylim(-u_lim, u_lim)
    ax_u.axhline(0.0, color="k", ls="--", lw=1.0, alpha=0.4)
    ax_u.axvline(t_switch, color="0.4", ls=":", lw=1.2, alpha=0.8, label="iLQR→LQR")
    ax_u.grid(True, alpha=0.3)
    ax_u.plot(t_u, us[:, 0], color="0.75", lw=1.3)
    (u_ln,) = ax_u.plot([], [], color="#3d5a80", lw=2.0, label="u")
    ax_u.legend(loc="upper right")

    def phase_name(k: int) -> str:
        return "iLQR swing-up" if k * DT <= t_switch + 1e-9 else "LQR hold"

    def draw_frame(k: int) -> None:
        x, a1, a2 = float(xs[k, 0]), float(xs[k, 1]), float(xs[k, 2])
        cart, p1, p2 = plant.tip_positions(x, a1, a2)
        cart_patch.set_x(cart[0] - cart_w / 2)
        rod1_ln.set_data([cart[0], p1[0]], [cart[1], p1[1]])
        rod2_ln.set_data([p1[0], p2[0]], [p1[1], p2[1]])
        joint_sc.set_data([p1[0]], [p1[1]])
        tip_sc.set_data([p2[0]], [p2[1]])
        cx = float(np.clip(x, -1.2, 1.2))
        ax_scene.set_xlim(cx - 2.0, cx + 2.0)
        time_txt.set_text(
            f"t={t[k]:5.2f}s  [{phase_name(k)}]   θ1={_wrap(a1):+.2f}  θ2={_wrap(a2):+.2f}"
        )
        th1_ln.set_data(t[: k + 1], th1[: k + 1])
        th2_ln.set_data(t[: k + 1], th2[: k + 1])
        u_ln.set_data(t_u[:k], us[:k, 0])
        fig.canvas.draw_idle()
        if not headless:
            fig.canvas.flush_events()
            plt.pause(0.001)

    if not headless:
        plt.ion()
        fig.show()
        fig.canvas.draw()
        fig.canvas.flush_events()

    for k in range(0, xs.shape[0]):
        step_start = time.time()
        draw_frame(k)
        if not headless:
            elapsed = time.time() - step_start
            if elapsed < DT:
                time.sleep(DT - elapsed)

    out = FIG_DIR / "double_cartpole_ilqr.png"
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
    parser.add_argument("--headless", action="store_true", help="no live window")
    args = parser.parse_args()
    set_seed(0)
    print(f"Double cart-pole iLQR [{'headless' if args.headless else 'live-plot'}]")
    run(args.headless)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
