#!/usr/bin/env python3
"""Planar quadrotor altitude P / PD / PID in MuJoCo + live Matplotlib.

Usage
-----
  python tutorials/altitude_control_pid.py p
  python tutorials/altitude_control_pid.py pd
  python tutorials/altitude_control_pid.py pid
  python tutorials/altitude_control_pid.py pid --headless

Equal thrust on both rotors (stay level). Derivative uses measured
vertical velocity ``zd`` (no setpoint kick):

    P:   T = m g + Kp e
    PD:  T = m g + Kp e - Kd zd
    PID: T = m g + Kp e + Ki ∫e dt - Kd zd
    where e = z_ref - z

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

from control_planning.systems.mujoco_sim import MujocoSim
from control_planning.utils.paths import SIMPLE_MODELS_DIR, ensure_repo_on_path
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

    sim = MujocoSim(SIMPLE_MODELS_DIR / "planar_quadrotor.xml")
    model, data = sim.model, sim.data
    mass = float(model.body_mass[1])
    g = abs(float(model.opt.gravity[2]))
    hover_each = 0.5 * mass * g
    Kp = 8.0
    Ki = 1.0 if mode == "pid" else 0.0
    Kd = 4.0 if mode in {"pd", "pid"} else 0.0
    z_ref = 1.5
    z0 = 0.8
    u_max = float(model.actuator_ctrlrange[0, 1])
    horizon = 8.0
    dt = sim.dt
    n_steps = int(round(horizon / dt))
    i_err = 0.0
    i_max = 1.0  # anti-windup on altitude error integral

    renderer = None
    cam = None
    try:
        renderer = mujoco.Renderer(model, height=360, width=640)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.lookat[:] = [0.0, 0.0, z_ref]
        cam.distance = 4.0
        cam.elevation = -15
        cam.azimuth = 90
    except Exception as exc:  # noqa: BLE001
        print(f"MuJoCo Renderer unavailable ({exc}); altitude plot only.")

    if renderer is not None:
        fig, (ax_scene, ax_alt) = plt.subplots(
            2, 1, figsize=(8, 7), gridspec_kw={"height_ratios": [1.2, 1.0]}
        )
        ax_scene.set_title("MuJoCo render (red ghost = altitude reference)")
        ax_scene.axis("off")
        scene_img = ax_scene.imshow(np.zeros((360, 640, 3), dtype=np.uint8))
    else:
        fig, ax_alt = plt.subplots(figsize=(8, 3.5))
        scene_img = None

    parts = [f"Kp={Kp}"]
    if mode == "pid":
        parts.append(f"Ki={Ki}")
    if mode in {"pd", "pid"}:
        parts.append(f"Kd={Kd}")
    gain_txt = ", ".join(parts)
    fig.suptitle(
        f"Quadrotor altitude {mode.upper()}-control  ({gain_txt}, hover/rotor={hover_each:.2f} N)"
    )
    ax_alt.set_xlabel("time (s)")
    ax_alt.set_ylabel("altitude z (m)")
    ax_alt.set_xlim(0.0, horizon)
    ax_alt.set_ylim(0.0, 2.5)
    ax_alt.grid(True, alpha=0.3)
    (ref_ln,) = ax_alt.plot([], [], "k--", lw=1.8, label="z_ref")
    (z_ln,) = ax_alt.plot([], [], "C0-", lw=2.0, label="z (MuJoCo)")
    ax_alt.legend(loc="lower right")

    if not headless:
        plt.ion()
        fig.show()
        fig.canvas.draw()
        fig.canvas.flush_events()

    t_hist: list[float] = [0.0]
    z_hist: list[float] = [z0]
    ref_hist: list[float] = [z_ref]

    def thrust(z: float, zd: float, integral: float) -> np.ndarray:
        e = z_ref - z
        T = mass * g + Kp * e + Ki * integral - Kd * zd
        u = float(np.clip(0.5 * T, 0.0, u_max))
        return np.array([u, u])

    def _add_reference_target(scn: mujoco.MjvScene) -> None:
        red = np.array([1.0, 0.15, 0.1, 0.75], dtype=np.float32)
        mat = np.eye(3).flatten()

        def _geom(geom_type, size, pos) -> None:
            if scn.ngeom >= scn.maxgeom:
                return
            mujoco.mjv_initGeom(
                scn.geoms[scn.ngeom],
                type=geom_type,
                size=np.asarray(size, dtype=float),
                pos=np.asarray(pos, dtype=float),
                mat=mat,
                rgba=red,
            )
            scn.ngeom += 1

        _geom(mujoco.mjtGeom.mjGEOM_BOX, [0.15, 0.03, 0.02], [0.0, 0.0, z_ref])
        _geom(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.06, 0.005, 0.0], [-0.15, 0.0, z_ref + 0.02])
        _geom(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.06, 0.005, 0.0], [0.15, 0.0, z_ref + 0.02])

    def redraw() -> None:
        if renderer is not None and scene_img is not None:
            renderer.update_scene(data, camera=cam)
            _add_reference_target(renderer.scene)
            scene_img.set_data(renderer.render())
        ref_ln.set_data(t_hist, ref_hist)
        z_ln.set_data(t_hist, z_hist)
        fig.canvas.draw_idle()
        if not headless:
            fig.canvas.flush_events()
            plt.pause(0.001)

    mujoco.mj_resetData(model, data)
    data.qpos[:] = np.array([0.0, z0, 0.0])
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    redraw()

    print(f"MuJoCo altitude {mode.upper()} — mj_step + live Matplotlib (plain python)")
    for k in range(n_steps):
        step_start = time.time()
        z = float(data.qpos[1])
        zd = float(data.qvel[1])
        e = z_ref - z
        if mode == "pid" and abs(e) < 0.35:
            # Integrate only near setpoint so climb transient does not wind up.
            i_err = float(np.clip(i_err + e * dt, -i_max, i_max))
        data.ctrl[:] = thrust(z, zd, i_err)
        mujoco.mj_step(model, data)
        t_hist.append(float(data.time))
        z_hist.append(float(data.qpos[1]))
        ref_hist.append(z_ref)
        if k % 2 == 0 or k == n_steps - 1:
            redraw()
        if not headless:
            elapsed = time.time() - step_start
            if elapsed < dt:
                time.sleep(dt - elapsed)

    out = FIG_DIR / f"altitude_{mode}.png"
    fig.tight_layout()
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
