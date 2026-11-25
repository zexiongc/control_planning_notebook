"""Feedback controllers: PID, discrete LQR, linear MPC, tracking helpers."""

from .lqr import discrete_lqr, simulate_lqr_tracking
from .mpc import LinearMPC
from .pid import PID
from .trajectory import quintic_polynomial_1d

__all__ = [
    "PID",
    "LinearMPC",
    "discrete_lqr",
    "quintic_polynomial_1d",
    "simulate_lqr_tracking",
]
