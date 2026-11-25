"""Cart-pole linearization about the upright equilibrium."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import cont2discrete


@dataclass
class CartPoleLinear:
    """Local linear model for cart-pole upright balancing.

    State order used here (and in the MJCF joint order):
    ``[cart_pos, pole_angle, cart_vel, pole_ang_vel]``.
    Angle ``0`` is *upright*. Input ``u`` is horizontal force on the cart (N).
    """

    m_cart: float = 1.0
    m_pole: float = 0.1
    length: float = 0.5  # half-length to COM
    gravity: float = 9.81
    dt: float = 0.02

    def continuous_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        mc, mp, l, g = self.m_cart, self.m_pole, self.length, self.gravity
        # Standard linearized upright dynamics (frictionless).
        # See Underactuated Robotics / classical cart-pole notes.
        p = 4.0 * mc - mp  # related denominator factor with I = (1/3)m (2l)^2 ~ ml^2/3
        # Using common model with point mass at distance l and rod inertia neglected:
        # denom = mc + mp * sin^2 ≈ mc near upright; full linearization:
        total = mc + mp
        A = np.zeros((4, 4))
        B = np.zeros((4, 1))
        A[0, 2] = 1.0
        A[1, 3] = 1.0
        # With pole inertia I = mp * l^2 / 3 about COM for a rod of length 2l:
        I = mp * l * l / 3.0
        denom = (mc + mp) * (I + mp * l * l) - (mp * l) ** 2
        A[2, 1] = (mp**2 * g * l**2) / denom
        A[3, 1] = (mp * g * l * (mc + mp)) / denom
        B[2, 0] = (I + mp * l * l) / denom
        B[3, 0] = (mp * l) / denom
        return A, B

    def discrete_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        A, B = self.continuous_matrices()
        Ad, Bd, _, _, _ = cont2discrete((A, B, np.eye(4), np.zeros((4, 1))), self.dt, method="zoh")
        return Ad, Bd
