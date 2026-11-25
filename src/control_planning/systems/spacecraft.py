"""Rigid-body spacecraft attitude kinematics and dynamics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SpacecraftAttitude:
    """Attitude dynamics with quaternion kinematics.

    Quaternion ``q = [w, x, y, z]`` (scalar-first) maps body → inertial.
    Angular velocity ``omega`` is in the body frame (rad/s).
    Control torque ``tau`` is in the body frame (N·m).
    Inertia ``J`` is diagonal in the body principal axes.
    """

    inertia: np.ndarray | None = None
    dt: float = 0.05

    def __post_init__(self) -> None:
        if self.inertia is None:
            self.inertia = np.diag([1.0, 1.5, 2.0])
        self.inertia = np.asarray(self.inertia, dtype=float)
        self.inertia_inv = np.linalg.inv(self.inertia)

    def quaternion_multiply(self, q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        return np.array(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ]
        )

    def quaternion_error(self, q: np.ndarray, q_des: np.ndarray) -> np.ndarray:
        """Vector part of ``q_des^{-1} ⊗ q`` (attitude error in body)."""
        q_des_inv = np.array([q_des[0], -q_des[1], -q_des[2], -q_des[3]])
        qe = self.quaternion_multiply(q_des_inv, q)
        if qe[0] < 0:
            qe = -qe
        return qe[1:]

    def continuous_dynamics(self, q: np.ndarray, omega: np.ndarray, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w, x, y, z = q
        wx, wy, wz = omega
        q_dot = 0.5 * np.array(
            [
                -x * wx - y * wy - z * wz,
                w * wx + y * wz - z * wy,
                w * wy - x * wz + z * wx,
                w * wz + x * wy - y * wx,
            ]
        )
        omega_dot = self.inertia_inv @ (tau - np.cross(omega, self.inertia @ omega))
        return q_dot, omega_dot

    def step(self, q: np.ndarray, omega: np.ndarray, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # RK2 (Heun) for moderate accuracy.
        qd1, od1 = self.continuous_dynamics(q, omega, tau)
        q_mid = q + self.dt * qd1
        q_mid = q_mid / np.linalg.norm(q_mid)
        o_mid = omega + self.dt * od1
        qd2, od2 = self.continuous_dynamics(q_mid, o_mid, tau)
        q_n = q + 0.5 * self.dt * (qd1 + qd2)
        q_n = q_n / np.linalg.norm(q_n)
        o_n = omega + 0.5 * self.dt * (od1 + od2)
        return q_n, o_n

    def single_axis_step(self, theta: float, omega: float, tau: float, axis: int = 2) -> tuple[float, float]:
        """Scalar single-axis plant using principal inertia ``J[axis, axis]``."""
        J = float(self.inertia[axis, axis])
        omega_n = omega + self.dt * (tau / J)
        theta_n = theta + self.dt * omega  # semi-implicit feel: use old omega
        return theta_n, omega_n
