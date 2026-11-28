"""Iterative LQR (iLQR) for unconstrained discrete nonlinear trajectory optimization.

Simplification: this implementation does **not** enforce state or input
inequality constraints; line search only accepts cost decrease.

Stage/terminal costs are assumed **quadratic** about a goal (analytic gradients).
Dynamics Jacobians use finite differences unless ``fx_fu`` is provided.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


DynFn = Callable[[np.ndarray, np.ndarray], np.ndarray]
FxFuFn = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass
class ILQRResult:
    xs: np.ndarray
    us: np.ndarray
    costs: list[float] = field(default_factory=list)
    success: bool = True


@dataclass
class ILQR:
    """Classic iLQR: forward rollout → linearize → backward Riccati → line search.

    Cost model (quadratic about ``x_goal``):
      l(x,u) = (x-x_goal)' Q (x-x_goal) + u' R u
      lf(x)  = (x-x_goal)' Qf (x-x_goal)
    Angle wrap is applied to listed ``angle_idx`` components of the error.
    """

    f: DynFn
    n: int
    m: int
    N: int
    Q: np.ndarray
    R: np.ndarray
    Qf: np.ndarray
    x_goal: np.ndarray
    angle_idx: tuple[int, ...] = ()
    fx_fu: FxFuFn | None = None
    # Optional state-only extra cost: returns (c, lx, lxx). Soft obstacles etc.
    extra_state: Callable[[np.ndarray], tuple[float, np.ndarray, np.ndarray]] | None = None
    max_iter: int = 50
    tol: float = 1e-4
    fd_eps: float = 1e-5
    alphas: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.01)

    def _error(self, x: np.ndarray) -> np.ndarray:
        e = np.asarray(x, dtype=float) - self.x_goal
        for i in self.angle_idx:
            e[i] = (e[i] + np.pi) % (2.0 * np.pi) - np.pi
        return e

    def _extra(self, x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        if self.extra_state is None:
            return 0.0, np.zeros(self.n), np.zeros((self.n, self.n))
        return self.extra_state(np.asarray(x, dtype=float))

    def stage_cost(self, x: np.ndarray, u: np.ndarray, k: int = 0) -> float:
        e = self._error(x)
        c_ex, _, _ = self._extra(x)
        return float(e @ self.Q @ e + u @ self.R @ u + c_ex)

    def terminal_cost(self, x: np.ndarray) -> float:
        e = self._error(x)
        c_ex, _, _ = self._extra(x)
        return float(e @ self.Qf @ e + c_ex)

    def _fd_jacobians(self, x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.fx_fu is not None:
            return self.fx_fu(x, u)
        fx = np.zeros((self.n, self.n))
        fu = np.zeros((self.n, self.m))
        f0 = self.f(x, u)
        for i in range(self.n):
            e = np.zeros(self.n)
            e[i] = self.fd_eps
            fx[:, i] = (self.f(x + e, u) - f0) / self.fd_eps
        for i in range(self.m):
            e = np.zeros(self.m)
            e[i] = self.fd_eps
            fu[:, i] = (self.f(x, u + e) - f0) / self.fd_eps
        return fx, fu

    def rollout(self, x0: np.ndarray, us: np.ndarray) -> tuple[np.ndarray, float]:
        xs = np.zeros((self.N + 1, self.n))
        xs[0] = x0
        cost = 0.0
        for k in range(self.N):
            cost += self.stage_cost(xs[k], us[k], k)
            xs[k + 1] = self.f(xs[k], us[k])
        cost += self.terminal_cost(xs[-1])
        return xs, cost

    def solve(self, x0: np.ndarray, u_init: np.ndarray | None = None) -> ILQRResult:
        x0 = np.asarray(x0, dtype=float)
        us = np.zeros((self.N, self.m)) if u_init is None else np.asarray(u_init, dtype=float).copy()
        xs, cost = self.rollout(x0, us)
        costs = [cost]

        for _ in range(self.max_iter):
            # Terminal value derivatives
            eN = self._error(xs[-1])
            _, lxN, lxxN = self._extra(xs[-1])
            Vx = 2.0 * self.Qf @ eN + lxN
            Vxx = 2.0 * self.Qf + lxxN
            Vxx = 0.5 * (Vxx + Vxx.T)

            k_ff: list[np.ndarray] = [None] * self.N  # type: ignore[list-item]
            K_fb: list[np.ndarray] = [None] * self.N  # type: ignore[list-item]

            for k in reversed(range(self.N)):
                fx, fu = self._fd_jacobians(xs[k], us[k])
                e = self._error(xs[k])
                _, lx_ex, lxx_ex = self._extra(xs[k])
                lx = 2.0 * self.Q @ e + lx_ex
                lu = 2.0 * self.R @ us[k]
                lxx = 2.0 * self.Q + lxx_ex
                luu = 2.0 * self.R
                lux = np.zeros((self.m, self.n))

                Qx = lx + fx.T @ Vx
                Qu = lu + fu.T @ Vx
                Qxx = lxx + fx.T @ Vxx @ fx
                Quu = luu + fu.T @ Vxx @ fu
                Qux = lux + fu.T @ Vxx @ fx

                # Ensure Quu is SPD
                w, V = np.linalg.eigh(Quu)
                w = np.maximum(w, 1e-6)
                Quu_inv = V @ np.diag(1.0 / w) @ V.T

                k_ff[k] = -Quu_inv @ Qu
                K_fb[k] = -Quu_inv @ Qux

                Vx = Qx + K_fb[k].T @ Quu @ k_ff[k] + K_fb[k].T @ Qu + Qux.T @ k_ff[k]
                Vxx = Qxx + K_fb[k].T @ Quu @ K_fb[k] + K_fb[k].T @ Qux + Qux.T @ K_fb[k]
                Vxx = 0.5 * (Vxx + Vxx.T)

            improved = False
            for alpha in self.alphas:
                us_new = np.zeros_like(us)
                xs_new = np.zeros_like(xs)
                xs_new[0] = x0
                for k in range(self.N):
                    us_new[k] = us[k] + alpha * k_ff[k] + K_fb[k] @ (xs_new[k] - xs[k])
                    xs_new[k + 1] = self.f(xs_new[k], us_new[k])
                new_cost = sum(self.stage_cost(xs_new[k], us_new[k], k) for k in range(self.N))
                new_cost += self.terminal_cost(xs_new[-1])
                if new_cost < cost - 1e-6:
                    xs, us, cost = xs_new, us_new, new_cost
                    costs.append(cost)
                    improved = True
                    break
            if not improved:
                break
            if len(costs) >= 2 and abs(costs[-2] - costs[-1]) < self.tol:
                break

        return ILQRResult(xs=xs, us=us, costs=costs, success=True)
