"""Planar differential-drive kinematics for planning and tracking demos."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DiffDriveKinematics:
    """Unicycle / differential-drive kinematics.

    State ``[x, y, theta]`` in meters and radians (world frame, CCW positive).
    Input ``[v, omega]``: linear speed (m/s) and yaw rate (rad/s).
    Wheel commands can be recovered from ``(v, omega)`` via track width ``b``.
    """

    wheel_radius: float = 0.05
    track_width: float = 0.20
    dt: float = 0.05

    def step(self, state: np.ndarray, u: np.ndarray) -> np.ndarray:
        x, y, th = state
        v, w = u
        # Exact integration for constant (v, w) over dt.
        if abs(w) < 1e-9:
            x_n = x + v * np.cos(th) * self.dt
            y_n = y + v * np.sin(th) * self.dt
            th_n = th
        else:
            x_n = x + (v / w) * (np.sin(th + w * self.dt) - np.sin(th))
            y_n = y - (v / w) * (np.cos(th + w * self.dt) - np.cos(th))
            th_n = th + w * self.dt
        return np.array([x_n, y_n, _wrap(th_n)])

    def body_to_wheel(self, v: float, omega: float) -> np.ndarray:
        """Map body twist to left/right wheel angular velocities (rad/s)."""
        b = self.track_width
        r = self.wheel_radius
        v_l = v - 0.5 * omega * b
        v_r = v + 0.5 * omega * b
        return np.array([v_l / r, v_r / r])

    def simulate(self, x0: np.ndarray, controls: np.ndarray) -> np.ndarray:
        x = np.asarray(x0, dtype=float).copy()
        traj = [x.copy()]
        for u in controls:
            x = self.step(x, u)
            traj.append(x.copy())
        return np.asarray(traj)


def _wrap(angle: float) -> float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi
