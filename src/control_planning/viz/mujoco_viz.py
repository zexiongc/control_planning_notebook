"""Live MuJoCo simulation helpers (viewer + optional signal plot).

On macOS the native viewer must run under ``mjpython`` (MuJoCo's Cocoa wrapper).
Call ``ensure_mjpython()`` at the start of interactive demos; it re-execs itself
when needed. Headless runs use plain ``python`` and never open a viewer.
"""

from __future__ import annotations

import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np


def under_mjpython() -> bool:
    name = Path(sys.executable).name.lower()
    return "mjpython" in name or os.environ.get("MUJOCO_MJPYTHON", "") == "1"


def find_mjpython() -> str | None:
    """Prefer the mjpython next to the active interpreter, then PATH."""
    here = Path(sys.executable).resolve().parent / "mjpython"
    if here.exists():
        return str(here)
    return shutil.which("mjpython")


def ensure_mjpython() -> None:
    """On macOS, re-exec this process with ``mjpython`` so ``launch_passive`` works.

    No-op on Linux/Windows, when already under mjpython, or when
    ``MUJOCO_SKIP_MJPYTHON=1``.
    """
    if platform.system() != "Darwin":
        return
    if under_mjpython():
        return
    if os.environ.get("MUJOCO_SKIP_MJPYTHON", "").strip() in {"1", "true", "yes"}:
        return
    mjpy = find_mjpython()
    if mjpy is None:
        raise RuntimeError(
            "On macOS, MuJoCo's interactive viewer requires `mjpython`.\n"
            "Install mujoco in this venv (it provides `.venv/bin/mjpython`), then run:\n"
            f"  mjpython {' '.join(sys.argv)}\n"
            "Or re-run the same command; demos call ensure_mjpython() automatically."
        )
    print(f"macOS: re-launching under mjpython\n  {mjpy} {' '.join(sys.argv)}")
    os.environ["MUJOCO_MJPYTHON"] = "1"
    os.execv(mjpy, [mjpy, *sys.argv])


def _cam_lookat(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    if model.nbody > 1:
        return data.xpos[1].copy()
    return np.zeros(3)


def _setup_cam(viewer, model, data, distance: float = 3.0) -> None:
    viewer.cam.lookat[:] = _cam_lookat(model, data)
    viewer.cam.distance = distance


def add_sphere(viewer, pos: np.ndarray, radius: float, rgba: tuple[float, float, float, float]) -> None:
    """Append a sphere to ``viewer.user_scn`` (call under ``viewer.lock()``)."""
    scn = viewer.user_scn
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(
        scn.geoms[scn.ngeom],
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=np.array([radius, 0.0, 0.0]),
        pos=np.asarray(pos, dtype=float).reshape(3),
        mat=np.eye(3).flatten(),
        rgba=np.asarray(rgba, dtype=np.float32),
    )
    scn.ngeom += 1


def add_capsule(
    viewer,
    from_pos: np.ndarray,
    to_pos: np.ndarray,
    radius: float,
    rgba: tuple[float, float, float, float],
) -> None:
    """Append a capsule segment to ``viewer.user_scn``."""
    scn = viewer.user_scn
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=np.zeros(3),
        pos=np.zeros(3),
        mat=np.eye(3).flatten(),
        rgba=np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(
        g,
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        width=radius,
        from_=np.asarray(from_pos, dtype=float).reshape(3),
        to=np.asarray(to_pos, dtype=float).reshape(3),
    )
    scn.ngeom += 1


def clear_user_scn(viewer) -> None:
    viewer.user_scn.ngeom = 0


def launch_passive(model, data):
    """Open MuJoCo's passive viewer (on macOS requires ``mjpython``)."""
    from mujoco import viewer as mj_viewer

    if platform.system() == "Darwin" and not under_mjpython():
        ensure_mjpython()  # re-exec; if skipped, surface a clear error
        raise RuntimeError(
            "`launch_passive` on macOS requires mjpython. "
            "Re-run with: mjpython " + " ".join(sys.argv)
        )
    return mj_viewer.launch_passive(model, data)


# Back-compat alias
_launch_passive = launch_passive


def simulate_closed_loop(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    horizon: float,
    control_fn: Callable[[mujoco.MjModel, mujoco.MjData, int], np.ndarray],
    qpos0: np.ndarray | None = None,
    qvel0: np.ndarray | None = None,
    *,
    headless: bool = False,
    realtime: bool = True,
    title: str = "MuJoCo",
    cam_distance: float = 3.0,
    on_step: Callable[[int, mujoco.MjData, np.ndarray], None] | None = None,
) -> dict[str, np.ndarray]:
    """Run closed-loop ``mj_step``. Opens MuJoCo viewer unless ``headless``."""
    mujoco.mj_resetData(model, data)
    if qpos0 is not None:
        data.qpos[:] = qpos0
    if qvel0 is not None:
        data.qvel[:] = qvel0
    mujoco.mj_forward(model, data)

    dt = float(model.opt.timestep)
    n_steps = int(np.round(horizon / dt))
    nq, nv, nu = model.nq, model.nv, model.nu
    t_log = np.zeros(n_steps + 1)
    qpos = np.zeros((n_steps + 1, nq))
    qvel = np.zeros((n_steps + 1, nv))
    ctrl = np.zeros((n_steps, nu))
    qpos[0] = data.qpos.copy()
    qvel[0] = data.qvel.copy()

    def _one_step(k: int) -> None:
        u = np.asarray(control_fn(model, data, k), dtype=float).reshape(-1)
        ctrl[k, : u.size] = u
        data.ctrl[: u.size] = u
        mujoco.mj_step(model, data)
        t_log[k + 1] = data.time
        qpos[k + 1] = data.qpos.copy()
        qvel[k + 1] = data.qvel.copy()
        if on_step is not None:
            on_step(k, data, u)

    if headless:
        for k in range(n_steps):
            _one_step(k)
        return {"t": t_log, "qpos": qpos, "qvel": qvel, "ctrl": ctrl, "dt": dt}

    print(f"{title}: MuJoCo live (close window to stop early)")
    with _launch_passive(model, data) as viewer:
        _setup_cam(viewer, model, data, cam_distance)
        k = 0
        while viewer.is_running() and k < n_steps:
            step_start = time.time()
            _one_step(k)
            viewer.sync()
            k += 1
            if realtime:
                elapsed = time.time() - step_start
                if elapsed < dt:
                    time.sleep(dt - elapsed)
        n = k
        return {
            "t": t_log[: n + 1],
            "qpos": qpos[: n + 1],
            "qvel": qvel[: n + 1],
            "ctrl": ctrl[:n],
            "dt": dt,
        }


def playback_live(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    qpos_traj: np.ndarray,
    *,
    dt: float | None = None,
    headless: bool = False,
    realtime: bool = True,
    title: str = "MuJoCo playback",
    cam_distance: float = 3.0,
    draw_fn: Callable | None = None,
) -> None:
    """Kinematic playback of ``qpos`` frames in the MuJoCo viewer."""
    dt = float(model.opt.timestep if dt is None else dt)
    qpos_traj = np.asarray(qpos_traj, dtype=float)

    def _frame(i: int) -> None:
        data.qpos[:] = qpos_traj[i]
        if data.qvel.size:
            data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

    if headless:
        for i in range(len(qpos_traj)):
            _frame(i)
            if draw_fn is not None:
                draw_fn(None, i, data)
        return

    print(f"{title}: MuJoCo playback ({len(qpos_traj)} frames)")
    with _launch_passive(model, data) as viewer:
        _setup_cam(viewer, model, data, cam_distance)
        i = 0
        while viewer.is_running() and i < len(qpos_traj):
            step_start = time.time()
            _frame(i)
            if draw_fn is not None:
                with viewer.lock():
                    draw_fn(viewer, i, data)
            viewer.sync()
            i += 1
            if realtime:
                elapsed = time.time() - step_start
                if elapsed < dt:
                    time.sleep(dt - elapsed)


def save_signal_plot(
    log: dict[str, np.ndarray],
    out_path: str | Path,
    y_keys: list[tuple[str, np.ndarray, str]],
    title: str,
) -> Path:
    """Save a simple Matplotlib time-series next to the MuJoCo run (not the live view)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t = log["t"]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for name, series, _color in y_keys:
        tt = t if len(series) == len(t) else t[: len(series)]
        if len(series) == len(t) - 1:
            tt = t[:-1]
        ax.plot(tt, series, label=name)
    ax.set_xlabel("time (s)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("saved", out_path)
    return out_path
