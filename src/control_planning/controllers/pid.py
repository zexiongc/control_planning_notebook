"""Classic PID controller with optional anti-windup clamp on the integral."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PID:
    """Parallel-form PID: ``u = Kp e + Ki ∫e + Kd ė``.

    For the 1-D slider position task, ``measurement`` is position and the
    derivative term uses measurement derivative (velocity) to avoid setpoint kicks.
    """

    Kp: float
    Ki: float = 0.0
    Kd: float = 0.0
    dt: float = 0.02
    u_min: float | None = None
    u_max: float | None = None
    integral: float = 0.0
    prev_meas: float | None = None

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_meas = None

    def __call__(self, setpoint: float, measurement: float) -> float:
        error = setpoint - measurement
        self.integral += error * self.dt
        if self.prev_meas is None:
            d_meas = 0.0
        else:
            d_meas = (measurement - self.prev_meas) / self.dt
        self.prev_meas = measurement
        # Derivative on measurement → minus sign so positive Kd damps.
        u = self.Kp * error + self.Ki * self.integral - self.Kd * d_meas
        if self.u_min is not None:
            u = max(self.u_min, u)
        if self.u_max is not None:
            u = min(self.u_max, u)
        return u
