"""Thin MuJoCo wrapper for headless closed-loop and playback demos."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np


@dataclass
class MujocoSim:
    """Load an MJCF model and step with optional control callback.

    Distinguishes *playback* (set ``qpos`` / ``qvel`` and call ``mj_forward``)
    from *closed-loop* simulation (write actuators and call ``mj_step``).
    """

    model_path: str | Path
    model: mujoco.MjModel = field(init=False)
    data: mujoco.MjData = field(init=False)

    def __post_init__(self) -> None:
        path = Path(self.model_path)
        if not path.exists():
            raise FileNotFoundError(f"MJCF model not found: {path}")
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)

    @property
    def dt(self) -> float:
        return float(self.model.opt.timestep)

    def reset(self, qpos: np.ndarray | None = None, qvel: np.ndarray | None = None) -> None:
        mujoco.mj_resetData(self.model, self.data)
        if qpos is not None:
            self.data.qpos[:] = qpos
        if qvel is not None:
            self.data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.data)

    def set_ctrl(self, ctrl: np.ndarray) -> None:
        self.data.ctrl[:] = ctrl

    def step(self, ctrl: np.ndarray | None = None) -> None:
        if ctrl is not None:
            self.set_ctrl(ctrl)
        mujoco.mj_step(self.model, self.data)

    def playback_configuration(self, qpos: np.ndarray, qvel: np.ndarray | None = None) -> None:
        """Kinematic playback: set configuration and recompute kinematics only."""
        self.data.qpos[:] = qpos
        if qvel is not None:
            self.data.qvel[:] = qvel
        else:
            self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def simulate(
        self,
        horizon: float,
        control_fn: Callable[[mujoco.MjModel, mujoco.MjData, int], np.ndarray],
        qpos0: np.ndarray | None = None,
        qvel0: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Closed-loop ``mj_step`` rollout returning logged trajectories."""
        self.reset(qpos0, qvel0)
        n_steps = int(np.round(horizon / self.dt))
        nq, nv, nu = self.model.nq, self.model.nv, self.model.nu
        time = np.zeros(n_steps + 1)
        qpos = np.zeros((n_steps + 1, nq))
        qvel = np.zeros((n_steps + 1, nv))
        ctrl = np.zeros((n_steps, nu))
        qpos[0] = self.data.qpos.copy()
        qvel[0] = self.data.qvel.copy()
        for k in range(n_steps):
            u = np.asarray(control_fn(self.model, self.data, k), dtype=float).reshape(-1)
            ctrl[k] = u
            self.step(u)
            time[k + 1] = self.data.time
            qpos[k + 1] = self.data.qpos.copy()
            qvel[k + 1] = self.data.qvel.copy()
        return {"t": time, "qpos": qpos, "qvel": qvel, "ctrl": ctrl, "dt": self.dt}
