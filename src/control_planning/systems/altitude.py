"""1-D altitude plant ``m z̈ = T - m g`` (level hover thrust)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AltitudePlant:
    """Point-mass altitude. State ``(z, ż)``, input total thrust ``T ≥ 0``."""

    mass: float = 0.4
    gravity: float = 9.81
    dt: float = 0.02
    damping: float = 0.8  # vertical drag
    t_max: float = 20.0

    @property
    def hover_thrust(self) -> float:
        return self.mass * self.gravity

    def step(self, z: float, zd: float, thrust: float) -> tuple[float, float]:
        t = float(np.clip(thrust, 0.0, self.t_max))
        zdd = (t - self.mass * self.gravity - self.damping * zd) / self.mass
        zd_n = zd + self.dt * zdd
        z_n = z + self.dt * zd_n
        return float(z_n), float(zd_n)
