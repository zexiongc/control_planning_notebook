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


def simulate_lqr_tracking(
    Ad: np.ndarray,
    Bd: np.ndarray,
    K: np.ndarray,
    x0: np.ndarray,
    x_ref: np.ndarray,
    u_ref: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Track a reference with affine LQR: ``u = u_ref - K (x - x_ref)``.

    ``x_ref`` has shape ``(T+1, n)``, optional ``u_ref`` shape ``(T, m)``.
    Returns state trajectory ``(T+1, n)`` and controls ``(T, m)``.
    """
    x = np.asarray(x0, dtype=float).copy()
    T = x_ref.shape[0] - 1
    m = Bd.shape[1]
    xs = [x.copy()]
    us = []
    for k in range(T):
        xref = x_ref[k]
        uref = np.zeros(m) if u_ref is None else u_ref[k]
        u = uref - (K @ (x - xref))
        us.append(u.copy())
        x = Ad @ x + Bd @ u
        xs.append(x.copy())
    return np.asarray(xs), np.asarray(us)
