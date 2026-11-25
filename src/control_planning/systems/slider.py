"""1-D mass-spring-damper / free slider used as a shared regulation plant."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Slider1D:
    """Point mass on a line: ``m x_dd = u - b x_d + d``.

    State ``x = [position, velocity]``, input ``u`` (force), optional constant
    disturbance ``d`` (N). Units: m, m/s, N, kg, N·s/m.
    """

    mass: float = 1.0
    damping: float = 0.1
    dt: float = 0.02

    def continuous_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        A = np.array([[0.0, 1.0], [0.0, -self.damping / self.mass]])
        B = np.array([[0.0], [1.0 / self.mass]])
        return A, B

    def discrete_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """Exact ZOH discretization of the double-integrator-with-damping plant."""
        A, B = self.continuous_matrices()
        # Use matrix exponential via scipy-free series for 2x2 accuracy.
        # For this affine linear system, exact formulas are available.
        m, b, dt = self.mass, self.damping, self.dt
        if abs(b) < 1e-12:
            Ad = np.array([[1.0, dt], [0.0, 1.0]])
            Bd = np.array([[0.5 * dt**2 / m], [dt / m]])
        else:
            e = np.exp(-b * dt / m)
            Ad = np.array([[1.0, (m / b) * (1.0 - e)], [0.0, e]])
            Bd = np.array(
                [
                    [dt / b - (m / b**2) * (1.0 - e)],
                    [(1.0 - e) / b],
                ]
            )
        return Ad, Bd

    def step(self, state: np.ndarray, u: float, disturbance: float = 0.0) -> np.ndarray:
        Ad, Bd = self.discrete_matrices()
        # Disturbance enters through the same channel as force.
        return Ad @ state + Bd.flatten() * (u + disturbance)

    def simulate(
        self,
        x0: np.ndarray,
        controls: np.ndarray,
        disturbance: float = 0.0,
    ) -> np.ndarray:
        x = np.asarray(x0, dtype=float).copy()
        traj = [x.copy()]
        for u in controls:
            x = self.step(x, float(u), disturbance=disturbance)
            traj.append(x.copy())
        return np.asarray(traj)
