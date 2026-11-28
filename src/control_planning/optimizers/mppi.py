"""Model Predictive Path Integral (MPPI) control / trajectory optimization.

Open-loop iterative sampler: perturb a nominal control sequence, roll out,
reweight by cost-to-go, and update the mean. No gradients; works with
non-smooth stage costs (e.g. soft obstacles).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


DynFn = Callable[[np.ndarray, np.ndarray], np.ndarray]
StageCostFn = Callable[[np.ndarray, np.ndarray, int], float]
TerminalCostFn = Callable[[np.ndarray], float]


@dataclass
class MPPIResult:
    xs: np.ndarray
    us: np.ndarray
    costs: list[float] = field(default_factory=list)
    success: bool = True


@dataclass
class MPPI:
    """Iterative MPPI over a fixed horizon (Williams et al. style weights).

    Parameters
    ----------
    noise_std
        Per-input Gaussian std for exploration (length ``m``).
    temperature
        Softmax temperature ``λ``; smaller → greedier toward best samples.
    """

    f: DynFn
    stage_cost: StageCostFn
    terminal_cost: TerminalCostFn
    n: int
    m: int
    N: int
    noise_std: np.ndarray
    temperature: float = 0.5
    n_samples: int = 128
    n_iters: int = 40
    noise_decay: float = 0.97  # per-iteration std multiplier (≥0)
    u_min: np.ndarray | None = None
    u_max: np.ndarray | None = None
    seed: int = 0

    def _clip(self, us: np.ndarray) -> np.ndarray:
        out = us
        if self.u_min is not None:
            out = np.maximum(out, self.u_min)
        if self.u_max is not None:
            out = np.minimum(out, self.u_max)
        return out

    def _rollout_cost(self, x0: np.ndarray, us: np.ndarray) -> tuple[np.ndarray, float]:
        xs = np.zeros((self.N + 1, self.n))
        xs[0] = x0
        cost = 0.0
        for k in range(self.N):
            cost += self.stage_cost(xs[k], us[k], k)
            xs[k + 1] = self.f(xs[k], us[k])
        cost += self.terminal_cost(xs[-1])
        return xs, float(cost)

    def solve(self, x0: np.ndarray, u_init: np.ndarray | None = None) -> MPPIResult:
        x0 = np.asarray(x0, dtype=float).ravel()
        rng = np.random.default_rng(self.seed)
        sigma = np.asarray(self.noise_std, dtype=float).ravel()
        us = (
            np.zeros((self.N, self.m))
            if u_init is None
            else np.asarray(u_init, dtype=float).copy()
        )
        us = self._clip(us)
        costs: list[float] = []
        xs, cost0 = self._rollout_cost(x0, us)
        costs.append(cost0)

        sigma_k = sigma.copy()
        for _ in range(self.n_iters):
            noise = rng.normal(0.0, 1.0, size=(self.n_samples, self.N, self.m)) * sigma_k
            sample_costs = np.empty(self.n_samples)
            for i in range(self.n_samples):
                us_i = self._clip(us + noise[i])
                _, sample_costs[i] = self._rollout_cost(x0, us_i)

            s_min = float(np.min(sample_costs))
            weights = np.exp(-(sample_costs - s_min) / max(self.temperature, 1e-9))
            weights /= np.sum(weights) + 1e-12

            du = np.einsum("i,ijk->jk", weights, noise)
            us = self._clip(us + du)
            xs, cost = self._rollout_cost(x0, us)
            costs.append(cost)
            sigma_k = np.maximum(sigma_k * self.noise_decay, 0.15 * sigma)

        return MPPIResult(xs=xs, us=us, costs=costs, success=True)
