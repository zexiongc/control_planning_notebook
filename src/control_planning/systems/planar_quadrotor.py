"""Planar (x–z) quadrotor dynamics for hover linearization and tracking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import cont2discrete


@dataclass
class PlanarQuadrotor:
    """2-D quadrotor in the vertical plane.

    State ``[x, z, theta, xd, zd, thetad]``: position (m), pitch (rad), rates.
    Input ``[u1, u2]``: left and right thruster forces (N). Total thrust
    ``T = u1 + u2``, torque ``tau = (u2 - u1) * arm``.
    Gravity acts in ``-z``. Hover equilibrium: ``theta=0``, ``u1=u2=mg/2``.
    """

    mass: float = 0.5
    inertia: float = 0.02
    arm: float = 0.15
    gravity: float = 9.81
    dt: float = 0.02

    def hover_thrust(self) -> np.ndarray:
        return np.array([0.5 * self.mass * self.gravity, 0.5 * self.mass * self.gravity])

    def continuous_dynamics(self, state: np.ndarray, u: np.ndarray) -> np.ndarray:
        x, z, th, xd, zd, thd = state
        u1, u2 = u
        T = u1 + u2
        tau = (u2 - u1) * self.arm
        xdd = -(T / self.mass) * np.sin(th)
        zdd = (T / self.mass) * np.cos(th) - self.gravity
        thdd = tau / self.inertia
        return np.array([xd, zd, thd, xdd, zdd, thdd])

    def step(self, state: np.ndarray, u: np.ndarray) -> np.ndarray:
        # RK4 for the prediction / planner model.
        k1 = self.continuous_dynamics(state, u)
        k2 = self.continuous_dynamics(state + 0.5 * self.dt * k1, u)
        k3 = self.continuous_dynamics(state + 0.5 * self.dt * k2, u)
        k4 = self.continuous_dynamics(state + self.dt * k3, u)
        return state + (self.dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    def linearize_hover(self) -> tuple[np.ndarray, np.ndarray]:
        """Continuous (A, B) about hover with ``du`` relative to hover thrust."""
        g = self.gravity
        m = self.mass
        I = self.inertia
        L = self.arm
        A = np.zeros((6, 6))
        B = np.zeros((6, 2))
        A[0, 3] = 1.0
        A[1, 4] = 1.0
        A[2, 5] = 1.0
        A[3, 2] = -g
        # At hover T0 = mg, linearized: xdd ≈ -g * theta, zdd ≈ (du1+du2)/m
        B[4, 0] = 1.0 / m
        B[4, 1] = 1.0 / m
        B[5, 0] = -L / I
        B[5, 1] = L / I
        return A, B

    def discrete_hover(self) -> tuple[np.ndarray, np.ndarray]:
        A, B = self.linearize_hover()
        Ad, Bd, _, _, _ = cont2discrete((A, B, np.eye(6), np.zeros((6, 2))), self.dt, method="zoh")
        return Ad, Bd
