"""Nonlinear cart-pole (θ = 0 upright) with RK4 stepping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CartPole:
    """Cart + point-mass pole. State ``[x, θ, ẋ, θ̇]``, input cart force ``u``.

    Angle ``θ`` is from upright (+z); tip is at ``(x + L sin θ, L cos θ)``.
    """

    m_cart: float = 1.0
    m_pole: float = 0.1
    length: float = 1.0
    gravity: float = 9.81
    dt: float = 0.02
    u_max: float = 50.0

    def continuous(self, state: np.ndarray, u: float) -> np.ndarray:
        s = np.asarray(state, dtype=float)
        x, th, dx, dth = float(s[0]), float(s[1]), float(s[2]), float(s[3])
        mc, mp, L, g = self.m_cart, self.m_pole, self.length, self.gravity
        u = float(np.clip(u, -self.u_max, self.u_max))
        c, sth = np.cos(th), np.sin(th)
        # Point-mass pole at distance L; frictionless.
        denom = mc + mp * sth * sth
        xdd = (u + mp * sth * (L * dth * dth + g * c)) / denom
        thdd = (-c * u - mp * L * dth * dth * c * sth - (mc + mp) * g * sth) / (L * denom)
        return np.array([dx, dth, xdd, thdd])

    def step(self, state: np.ndarray, u: float) -> np.ndarray:
        """RK4 discrete step."""
        s = np.asarray(state, dtype=float)
        dt = self.dt
        k1 = self.continuous(s, u)
        k2 = self.continuous(s + 0.5 * dt * k1, u)
        k3 = self.continuous(s + 0.5 * dt * k2, u)
        k4 = self.continuous(s + dt * k3, u)
        return s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def tip_positions(self, x: float, theta: float) -> tuple[np.ndarray, np.ndarray]:
        cart = np.array([x, 0.0])
        tip = cart + np.array([self.length * np.sin(theta), self.length * np.cos(theta)])
        return cart, tip

    def discrete_linearize(
        self,
        x_eq: np.ndarray | None = None,
        u_eq: float = 0.0,
        eps: float = 1e-5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Finite-difference discrete linearization ``x+ = Ad x + Bd u``."""
        x0 = np.zeros(4) if x_eq is None else np.asarray(x_eq, dtype=float).copy()
        f0 = self.step(x0, u_eq)
        Ad = np.zeros((4, 4))
        Bd = np.zeros((4, 1))
        for i in range(4):
            e = np.zeros(4)
            e[i] = eps
            Ad[:, i] = (self.step(x0 + e, u_eq) - f0) / eps
        Bd[:, 0] = (self.step(x0, u_eq + eps) - f0) / eps
        return Ad, Bd
