"""Discrete-time infinite-horizon LQR via the discrete algebraic Riccati equation."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_are


def discrete_lqr(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return gain ``K`` and Riccati solution ``P`` for ``u = -K x``.

    Solves the DARE ``P = A'PA - A'PB (R + B'PB)^{-1} B'PA + Q`` and sets
    ``K = (R + B'PB)^{-1} B'PA``.
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    Q = np.asarray(Q, dtype=float)
    R = np.asarray(R, dtype=float)
    P = solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return K, P
