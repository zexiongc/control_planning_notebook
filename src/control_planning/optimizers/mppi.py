"""Model Predictive Path Integral (MPPI) control.

Implements the information-theoretic update of Williams et al.: sample control
perturbations, roll out trajectories, weight by exponentiated cost, and apply
the weighted-average control in receding horizon.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


DynFn = Callable[[np.ndarray, np.ndarray], np.ndarray]
CostFn = Callable[[np.ndarray, np.ndarray], float]  # running cost c(x, u)
TermCostFn = Callable[[np.ndarray], float]


@dataclass
class MPPIResult:
    xs: np.ndarray
    us: np.ndarray
    sample_trajectories: list[np.ndarray] = field(default_factory=list)
    weights: np.ndarray | None = None


@dataclass
class MPPI:
    """MPPI with Gaussian control noise and optional input clamping."""

    f: DynFn
    running_cost: CostFn
    terminal_cost: TermCostFn
    n: int
    m: int
    horizon: int
    num_samples: int = 64
    noise_sigma: float | np.ndarray = 0.5
    temperature: float = 1.0
    u_min: float | np.ndarray | None = None
    u_max: float | np.ndarray | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        self.noise_sigma = np.broadcast_to(np.asarray(self.noise_sigma, dtype=float), (self.m,)).copy()
        self._rng = np.random.default_rng(self.seed)
        self.U = np.zeros((self.horizon, self.m))

    def _clip(self, U: np.ndarray) -> np.ndarray:
        out = U.copy()
        if self.u_min is not None:
            out = np.maximum(out, self.u_min)
        if self.u_max is not None:
            out = np.minimum(out, self.u_max)
        return out

    def score_and_update(self, x0: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
        """Sample, score, and update the nominal control sequence. Returns U, samples, weights."""
        K, T, m = self.num_samples, self.horizon, self.m
        noise = self._rng.normal(0.0, 1.0, size=(K, T, m)) * self.noise_sigma
        costs = np.zeros(K)
        trajs: list[np.ndarray] = []
        for i in range(K):
            x = np.asarray(x0, dtype=float).copy()
            xs = [x.copy()]
            for t in range(T):
                u = self._clip(self.U[t] + noise[i, t])
                costs[i] += self.running_cost(x, u)
                x = self.f(x, u)
                xs.append(x.copy())
            costs[i] += self.terminal_cost(x)
            trajs.append(np.asarray(xs))

        beta = costs.min()
        weights = np.exp(-(costs - beta) / self.temperature)
        weights /= weights.sum() + 1e-12
        # Weighted noise update (Williams et al. form)
        for t in range(T):
            self.U[t] = self.U[t] + np.sum(weights[:, None] * noise[:, t, :], axis=0)
        self.U = self._clip(self.U)
        return self.U.copy(), trajs, weights

    def apply(self, x0: np.ndarray) -> np.ndarray:
        """Receding-horizon step: update sequence, apply first control, shift."""
        self.score_and_update(x0)
        u0 = self.U[0].copy()
        self.U = np.vstack([self.U[1:], self.U[-1:]])
        return u0

    def simulate(self, x0: np.ndarray, steps: int, store_samples_every: int | None = 10) -> MPPIResult:
        x = np.asarray(x0, dtype=float).copy()
        xs = [x.copy()]
        us = []
        sample_trajs: list[np.ndarray] = []
        last_w = None
        for k in range(steps):
            if store_samples_every is not None and k % store_samples_every == 0:
                _, trajs, last_w = self.score_and_update(x)
                sample_trajs.extend(trajs[:8])  # keep a few for plotting
                u = self.U[0].copy()
                self.U = np.vstack([self.U[1:], self.U[-1:]])
            else:
                u = self.apply(x)
            us.append(u)
            x = self.f(x, u)
            xs.append(x.copy())
        return MPPIResult(xs=np.asarray(xs), us=np.asarray(us), sample_trajectories=sample_trajs, weights=last_w)
