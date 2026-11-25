#!/usr/bin/env python3
"""Quadrotor altitude P / PD / PID with Matplotlib stick-figure animation.

Usage
-----
  python tutorials/altitude_control_pid.py p
  python tutorials/altitude_control_pid.py pd
  python tutorials/altitude_control_pid.py pid
  python tutorials/altitude_control_pid.py pid --headless

1-D plant ``m z̈ = T - m g - b ż``. Derivative uses measured vertical
velocity ``zd`` (no setpoint kick):

    P:   T = m g + Kp e
    PD:  T = m g + Kp e - Kd zd
    PID: T = m g + Kp e + Ki ∫e dt - Kd zd
    where e = z_ref - z
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np

from control_planning.systems.altitude import AltitudePlant
from control_planning.utils.paths import ensure_repo_on_path
from control_planning.utils.seed import set_seed

ensure_repo_on_path()
FIG_DIR = REPO / "docs" / "images"
FIG_DIR.mkdir(parents=True, exist_ok=True)

METHODS = ("p", "pd", "pid")


def run_altitude(mode: str, headless: bool) -> None:
    assert mode in METHODS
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
    from matplotlib.patches import Circle, FancyBboxPatch

    plant = AltitudePlant()
    mass, g, dt = plant.mass, plant.gravity, plant.dt
    hover = plant.hover_thrust
    Kp = 8.0
    Ki = 1.0 if mode == "pid" else 0.0
    Kd = 4.0 if mode in {"pd", "pid"} else 0.0
    z_ref = 1.5
    z = 0.8
    zd = 0.0
    horizon = 8.0
    n_steps = int(round(horizon / dt))
    i_err = 0.0
    i_max = 1.0

    fig = plt.figure(figsize=(10.0, 6.4), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.28)
    ax_scene = fig.add_subplot(gs[0, 0])
    ax_alt = fig.add_subplot(gs[1, 0])

    parts = [f"Kp={Kp}"]
    if mode == "pid":
        parts.append(f"Ki={Ki}")
    if mode in {"pd", "pid"}:
        parts.append(f"Kd={Kd}")
    fig.suptitle(f"Quadrotor altitude {mode.upper()}-control  ({', '.join(parts)}, hover={hover:.2f} N)")

    ax_scene.set_xlim(-1.2, 1.2)
    ax_scene.set_ylim(0.0, 2.5)
    ax_scene.set_aspect("equal")
    ax_scene.set_xlabel("x (m)")
    ax_scene.set_ylabel("z (m)")
    ax_scene.axhline(0.0, color="0.55", lw=1.0, zorder=0)
    ax_scene.axhline(z_ref, color="#c44536", ls="--", lw=1.4, alpha=0.7, label="z_ref")
    ax_scene.grid(True, alpha=0.25)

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
    ax_scene.add_patch(body)
    rotor_l = Circle((-0.18, z + 0.04), 0.07, facecolor="0.25", edgecolor="#1b2838", lw=1.0, alpha=0.7, zorder=4)
    rotor_r = Circle((0.18, z + 0.04), 0.07, facecolor="0.25", edgecolor="#1b2838", lw=1.0, alpha=0.7, zorder=4)
    ax_scene.add_patch(rotor_l)
    ax_scene.add_patch(rotor_r)
    time_txt = ax_scene.text(
        0.02, 0.96, "", transform=ax_scene.transAxes, va="top", fontsize=10, family="monospace"
    )
    ax_scene.legend(loc="upper right", framealpha=0.9)

    ax_alt.set_xlabel("time (s)")
    ax_alt.set_ylabel("altitude z (m)")
    ax_alt.set_xlim(0.0, horizon)
    ax_alt.set_ylim(0.0, 2.5)
    ax_alt.grid(True, alpha=0.3)
    (ref_ln,) = ax_alt.plot([], [], "k--", lw=1.8, label="z_ref")
    (z_ln,) = ax_alt.plot([], [], color="#3d5a80", lw=2.0, label="z")
    ax_alt.legend(loc="lower right")

    if not headless:
        plt.ion()
        fig.show()
        fig.canvas.draw()
        fig.canvas.flush_events()

    t_hist: list[float] = [0.0]
    z_hist: list[float] = [z]
    ref_hist: list[float] = [z_ref]

    def thrust(zval: float, zdval: float, integral: float) -> float:
        e = z_ref - zval
        t = mass * g + Kp * e + Ki * integral - Kd * zdval
        return float(np.clip(t, 0.0, plant.t_max))

    def redraw() -> None:
        body.set_y(z - body_h / 2)
        rotor_l.center = (-0.18, z + 0.04)
        rotor_r.center = (0.18, z + 0.04)
        time_txt.set_text(f"t={t_hist[-1]:5.2f}s   z={z:.3f} m")
        ref_ln.set_data(t_hist, ref_hist)
        z_ln.set_data(t_hist, z_hist)
        fig.canvas.draw_idle()
        if not headless:
            fig.canvas.flush_events()
            plt.pause(0.001)

    redraw()
    print(f"Altitude {mode.upper()} — NumPy plant + Matplotlib")
    for k in range(n_steps):
        step_start = time.time()
        e = z_ref - z
        if mode == "pid" and abs(e) < 0.35:
            i_err = float(np.clip(i_err + e * dt, -i_max, i_max))
        z, zd = plant.step(z, zd, thrust(z, zd, i_err))
        t_hist.append(float((k + 1) * dt))
        z_hist.append(z)
        ref_hist.append(z_ref)
        if k % 2 == 0 or k == n_steps - 1:
            redraw()
        if not headless:
            elapsed = time.time() - step_start
            if elapsed < dt:
                time.sleep(dt - elapsed)

    out = FIG_DIR / f"altitude_{mode}.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)
    print(f"final z={z_hist[-1]:.3f} m | z_ref={z_ref} | error={z_hist[-1] - z_ref:+.3f} m")
    if not headless:
        print("Close the figure window to finish.")
        plt.ioff()
        plt.show()
    else:
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", nargs="?", choices=METHODS, help="p | pd | pid")
    parser.add_argument("--headless", action="store_true", help="no live window")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list or args.method is None:
        print("Available methods:")
        for m in METHODS:
            print(" ", m)
        print("\nExample: python tutorials/altitude_control_pid.py p")
        if args.list or not sys.stdin.isatty():
            return 0
        choice = input("Method> ").strip().lower()
        if choice not in METHODS:
            print("unknown method")
            return 1
        args.method = choice
    set_seed(0)
    print(f"Altitude control: {args.method} [{'headless' if args.headless else 'live-plot'}]")
    run_altitude(args.method, args.headless)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
