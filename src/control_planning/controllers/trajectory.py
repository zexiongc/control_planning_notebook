"""Reference trajectory generators used by tracking notebooks."""

from __future__ import annotations

import numpy as np


def quintic_polynomial_1d(
    x0: float,
    xf: float,
    T: float,
    dt: float,
    v0: float = 0.0,
    vf: float = 0.0,
    a0: float = 0.0,
    af: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Minimum-jerk / quintic rest-to-rest (or general boundary) scalar trajectory.

    Solves for coefficients of ``x(t) = sum_{i=0}^{5} c_i t^i`` matching
    position, velocity, and acceleration at ``t=0`` and ``t=T``.

    Returns ``t, x, xd, xdd`` sampled at step ``dt`` (including the endpoint).
    """
    # Boundary conditions → linear system for c0..c5.
    # x(0)=x0, xd(0)=v0, xdd(0)=a0 fix c0,c1,c2.
    c0, c1, c2 = x0, v0, 0.5 * a0
    # At t=T:
    # c3 T^3 + c4 T^4 + c5 T^5 = xf - (c0 + c1 T + c2 T^2)
    # 3c3 T^2 + 4c4 T^3 + 5c5 T^4 = vf - (c1 + 2 c2 T)
    # 6c3 T + 12 c4 T^2 + 20 c5 T^3 = af - 2 c2
    T2, T3, T4, T5 = T**2, T**3, T**4, T**5
    A = np.array(
        [
            [T3, T4, T5],
            [3 * T2, 4 * T3, 5 * T4],
            [6 * T, 12 * T2, 20 * T3],
        ]
    )
    b = np.array(
        [
            xf - (c0 + c1 * T + c2 * T2),
            vf - (c1 + 2 * c2 * T),
            af - 2 * c2,
        ]
    )
    c3, c4, c5 = np.linalg.solve(A, b)
    t = np.arange(0.0, T + 0.5 * dt, dt)
    if t[-1] < T - 1e-12:
        t = np.append(t, T)
    x = c0 + c1 * t + c2 * t**2 + c3 * t**3 + c4 * t**4 + c5 * t**5
    xd = c1 + 2 * c2 * t + 3 * c3 * t**2 + 4 * c4 * t**3 + 5 * c5 * t**4
    xdd = 2 * c2 + 6 * c3 * t + 12 * c4 * t**2 + 20 * c5 * t**3
    return t, x, xd, xdd
