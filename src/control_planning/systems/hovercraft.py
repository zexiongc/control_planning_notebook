"""Planar hovercraft for kinodynamic planning.

State ``[x, y, θ, v]`` (heading ``θ``, forward speed ``v``).
Controls ``[a, ω]`` (forward accel, yaw rate):

    ẋ = v cos θ,   ẏ = v sin θ,   θ̇ = ω,   v̇ = a
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Hovercraft:
    dt: float = 0.05
    a_min: float = -1.2
    a_max: float = 1.5
    w_max: float = 1.6
    v_min: float = 0.0
    v_max: float = 2.2
    radius: float = 0.35  # collision disc radius (m)

    def clip_control(self, u: np.ndarray) -> np.ndarray:
        a = float(np.clip(u[0], self.a_min, self.a_max))
        w = float(np.clip(u[1], -self.w_max, self.w_max))
        return np.array([a, w], dtype=float)

    def continuous(self, state: np.ndarray, u: np.ndarray) -> np.ndarray:
        x, y, th, v = np.asarray(state, dtype=float).ravel()[:4]
        a, w = self.clip_control(u)
        return np.array([v * np.cos(th), v * np.sin(th), w, a], dtype=float)

    def step(self, state: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Single RK4 step with velocity clamping."""
        s = np.asarray(state, dtype=float).ravel()[:4].copy()
        u = self.clip_control(u)
        dt = self.dt
        k1 = self.continuous(s, u)
        k2 = self.continuous(s + 0.5 * dt * k1, u)
        k3 = self.continuous(s + 0.5 * dt * k2, u)
        k4 = self.continuous(s + dt * k3, u)
        s = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        s[2] = (s[2] + np.pi) % (2.0 * np.pi) - np.pi
        s[3] = float(np.clip(s[3], self.v_min, self.v_max))
        return s

    def propagate(
        self,
        state: np.ndarray,
        u: np.ndarray,
        duration: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Integrate for ``duration`` seconds. Returns ``(states, controls)``.

        ``states`` has shape ``(N+1, 4)`` including the start; ``controls`` ``(N, 2)``.
        """
        s = np.asarray(state, dtype=float).ravel()[:4].copy()
        u = self.clip_control(u)
        n = max(1, int(np.round(duration / self.dt)))
        xs = [s.copy()]
        us = []
        for _ in range(n):
            s = self.step(s, u)
            xs.append(s.copy())
            us.append(u.copy())
        return np.asarray(xs), np.asarray(us)
