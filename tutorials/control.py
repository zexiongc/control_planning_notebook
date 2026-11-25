from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np

from control_planning.controllers.lqr import discrete_lqr
from control_planning.controllers.pid import PID
from control_planning.controllers.trajectory import quintic_polynomial_1d
from control_planning.optimizers.ilqr import ILQR
from control_planning.optimizers.mppi import MPPI
from control_planning.systems.diff_drive import DiffDriveKinematics
from control_planning.systems.mujoco_sim import MujocoSim
from control_planning.systems.planar_quadrotor import PlanarQuadrotor
from control_planning.systems.spacecraft import SpacecraftAttitude
from control_planning.utils.paths import SIMPLE_MODELS_DIR, ensure_repo_on_path
from control_planning.utils.seed import set_seed
from control_planning.viz.mujoco_viz import (
    ensure_mjpython,
    launch_passive,
    playback_live,
    save_signal_plot,
    simulate_closed_loop,
)

ensure_repo_on_path()
FIG_DIR = REPO / "docs" / "images"
FIG_DIR.mkdir(parents=True, exist_ok=True)

METHODS = (
    "lqr",
    "ilqr",
    "mppi",
    "quadrotor",
    "spacecraft",
)


def _run_slider(kind: str, headless: bool) -> None:
    """P / PD / PID / LQR on the MuJoCo slider (force actuator, mj_step)."""
    sim = MujocoSim(SIMPLE_MODELS_DIR / "slider.xml")
    # Match plant params used for gain design to the MJCF (m=1, b=0.1, dt=0.02)
    from control_planning.systems.slider import Slider1D

    plant = Slider1D(mass=1.0, damping=0.1, dt=sim.dt)
    Ad, Bd = plant.discrete_matrices()
    disturbance = 2.0 if kind in {"p", "pd", "pid"} else 0.0

    if kind in {"p", "pd", "pid"}:
        gains = {"p": (8, 0, 0), "pd": (8, 0, 4), "pid": (8, 3, 4)}[kind]
        pid = PID(Kp=gains[0], Ki=gains[1], Kd=gains[2], dt=sim.dt, u_min=-20, u_max=20)

        def ctrl(model, data, k):
            # Constant disturbance enters as an additive force in the actuator channel.
            u = pid(1.0, float(data.qpos[0])) + disturbance
            return np.array([u])

        title = f"MuJoCo slider {kind.upper()} (d={disturbance} N baked into ctrl)"
    else:
        K, _ = discrete_lqr(Ad, Bd, np.diag([40.0, 1.0]), np.array([[0.1]]))
        goal = np.array([1.0, 0.0])

        def ctrl(model, data, k):
            x = np.array([data.qpos[0], data.qvel[0]])
            return np.array([float((-K @ (x - goal)).ravel()[0])])

        title = "MuJoCo slider discrete LQR"

    # Note: true constant disturbance on the plant would need an external force;
    # here PID demos include +d in the commanded force so steady-state behavior
    # of P/PD vs PID is still visible under a bias.
    log = simulate_closed_loop(
        sim.model,
        sim.data,
        horizon=6.0,
        control_fn=ctrl,
        qpos0=np.array([0.0]),
        qvel0=np.array([0.0]),
        headless=headless,
        title=title,
        cam_distance=2.5,
    )
    save_signal_plot(
        log,
        FIG_DIR / f"live_control_{kind}.png",
        [
            ("position", log["qpos"][:, 0], "C0"),
            ("force", log["ctrl"][:, 0], "C1"),
        ],
        title,
    )


def run_quadrotor(headless: bool) -> None:
    quad = PlanarQuadrotor(dt=0.02)
    Ad, Bd = quad.discrete_hover()
    K, _ = discrete_lqr(Ad, Bd, np.diag([20, 20, 5, 1, 1, 0.5]), np.diag([0.5, 0.5]))
    u0 = quad.hover_thrust()
    t_ref, xref, xdr, _ = quintic_polynomial_1d(0.0, 1.5, T=5.0, dt=0.02)
    Xref = np.zeros((len(t_ref), 6))
    Xref[:, 0], Xref[:, 1], Xref[:, 3] = xref, 1.0, xdr
    sim = MujocoSim(SIMPLE_MODELS_DIR / "planar_quadrotor.xml")

    def ctrl(model, data, k):
        x = np.array(
            [data.qpos[0], data.qpos[1], data.qpos[2], data.qvel[0], data.qvel[1], data.qvel[2]]
        )
        i = min(k, len(Xref) - 1)
        return np.clip(u0 - K @ (x - Xref[i]), 0.0, 8.0)

    log = simulate_closed_loop(
        sim.model,
        sim.data,
        horizon=5.0,
        control_fn=ctrl,
        qpos0=np.array([0.0, 1.0, 0.0]),
        qvel0=np.zeros(3),
        headless=headless,
        title="MuJoCo planar quadrotor LQR",
        cam_distance=4.0,
    )
    save_signal_plot(
        log,
        FIG_DIR / "live_control_quadrotor.png",
        [("x", log["qpos"][:, 0], "C0"), ("z", log["qpos"][:, 1], "C1")],
        "MuJoCo planar quadrotor",
    )


def run_spacecraft(headless: bool) -> None:
    craft = SpacecraftAttitude(dt=0.05)
    q_des = np.array([1.0, 0.0, 0.0, 0.0])
    sim = MujocoSim(SIMPLE_MODELS_DIR / "spacecraft.xml")
    qpos0 = np.zeros(sim.model.nq)
    qpos0[3:7] = np.array([0.6, 0.4, 0.3, 0.2])
    qpos0[3:7] /= np.linalg.norm(qpos0[3:7])
    qvel0 = np.zeros(sim.model.nv)
    qvel0[3:6] = np.array([0.2, -0.1, 0.15])

    def ctrl(model, data, k):
        qq = data.qpos[3:7].copy()
        R = data.xmat[model.body("craft").id].reshape(3, 3)
        w_body = R.T @ data.qvel[3:6]
        e = craft.quaternion_error(qq, q_des)
        return np.clip(-4.0 * e - 2.5 * w_body, -2.0, 2.0)

    log = simulate_closed_loop(
        sim.model,
        sim.data,
        horizon=12.0,
        control_fn=ctrl,
        qpos0=qpos0,
        qvel0=qvel0,
        headless=headless,
        title="MuJoCo spacecraft attitude PD",
        cam_distance=2.5,
    )
    # quaternion components
    save_signal_plot(
        log,
        FIG_DIR / "live_control_spacecraft.png",
        [(f"q{i}", log["qpos"][:, 3 + i], f"C{i}") for i in range(4)],
        "MuJoCo spacecraft quaternion",
    )


def _unicycle_to_mujoco_playback(xs: np.ndarray, headless: bool, title: str, out_name: str) -> None:
    """Show a unicycle (x,y,theta) trajectory as MuJoCo planar-point playback."""
    sim = MujocoSim(SIMPLE_MODELS_DIR / "plane_point.xml")
    # qpos = [x, y]; yaw via nose is fixed — rotate by setting only xy (nose points +x).
    # For clearer heading, we keep xy playback; nose indicates +x body of model.
    qpos_traj = np.column_stack([xs[:, 0], xs[:, 1]])
    playback_live(
        sim.model,
        sim.data,
        qpos_traj,
        dt=0.05,
        headless=headless,
        title=title,
        cam_distance=5.0,
    )
    # also save xy plot
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(xs[:, 0], xs[:, 1], "b-")
    ax.plot(xs[0, 0], xs[0, 1], "bo")
    ax.plot(xs[-1, 0], xs[-1, 1], "r*")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_title(title)
    path = FIG_DIR / out_name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def run_ilqr(headless: bool) -> None:
    robot = DiffDriveKinematics(dt=0.1)
    N, x0, xg = 50, np.array([0.0, 0.0, 0.0]), np.array([2.0, 1.5, 0.0])
    solver = ILQR(
        f=robot.step,
        n=3,
        m=2,
        N=N,
        Q=np.diag([2.0, 2.0, 0.3]),
        R=np.diag([0.05, 0.02]),
        Qf=np.diag([80.0, 80.0, 20.0]),
        x_goal=xg,
        angle_idx=(2,),
        max_iter=25,
    )
    result = solver.solve(x0, u_init=np.tile(np.array([0.45, 0.05]), (N, 1)))
    print(f"iLQR cost {result.costs[0]:.1f} → {result.costs[-1]:.1f}")
    _unicycle_to_mujoco_playback(
        result.xs, headless, "MuJoCo playback of iLQR unicycle trajectory", "live_control_ilqr.png"
    )


def run_mppi(headless: bool) -> None:
    robot = DiffDriveKinematics(dt=0.1)
    x = np.array([0.0, 0.0, 0.0])
    xg = np.array([2.0, 1.5, np.pi / 4])

    def running(state, u):
        e = state - xg
        e[2] = (e[2] + np.pi) % (2 * np.pi) - np.pi
        return float(e @ np.diag([2.0, 2.0, 0.3]) @ e + u @ np.diag([0.05, 0.02]) @ u)

    def terminal(state):
        e = state - xg
        e[2] = (e[2] + np.pi) % (2 * np.pi) - np.pi
        return float(e @ np.diag([50.0, 50.0, 5.0]) @ e)

    mppi = MPPI(
        f=robot.step,
        running_cost=running,
        terminal_cost=terminal,
        n=3,
        m=2,
        horizon=20,
        num_samples=64,
        noise_sigma=np.array([0.35, 0.4]),
        temperature=0.6,
        u_min=np.array([-0.2, -1.5]),
        u_max=np.array([0.9, 1.5]),
        seed=0,
    )
    mppi.U[:] = np.array([0.4, 0.0])
    xs = [x.copy()]
    for _ in range(40):
        u = mppi.apply(x)
        x = robot.step(x, u)
        xs.append(x.copy())
    _unicycle_to_mujoco_playback(
        np.asarray(xs), headless, "MuJoCo playback of MPPI execution", "live_control_mppi.png"
    )


RUNNERS = {
    "lqr": lambda h: _run_slider("lqr", h),
    "ilqr": run_ilqr,
    "mppi": run_mppi,
    "quadrotor": run_quadrotor,
    "spacecraft": run_spacecraft,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", nargs="?", choices=METHODS)
    parser.add_argument("--headless", action="store_true", help="no MuJoCo viewer window")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        print("Available methods:")
        for m in METHODS:
            print(" ", m)
        print("Altitude P/PD/PID: python tutorials/altitude_control_pid.py p")
        print("Cart-pole LQR:     python tutorials/cartpole_lqr.py")
        print("Car figure-8:      python tutorials/unicycle_figure8.py compare")
        print("Double cart-pole:  python tutorials/double_cartpole_ilqr.py")
        return 0
    if args.method is None:
        print("Available methods:")
        for m in METHODS:
            print(" ", m)
        print("\nExample: python tutorials/control.py lqr")
        print("Altitude:  python tutorials/altitude_control_pid.py p")
        print("Cart-pole: python tutorials/cartpole_lqr.py")
        print("Car 8:     python tutorials/unicycle_figure8.py compare")
        print("Double CP: python tutorials/double_cartpole_ilqr.py")
        if not sys.stdin.isatty():
            return 0
        choice = input("Method> ").strip().lower()
        if choice not in RUNNERS:
            print("unknown method")
            return 1
        args.method = choice
    set_seed(0)
    if not args.headless:
        ensure_mjpython()
    mode = "headless" if args.headless else "viewer"
    print(f"MuJoCo control: {args.method} [{mode}]")
    RUNNERS[args.method](args.headless)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
