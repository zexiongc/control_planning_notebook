"""Finite-difference linearization of a MuJoCo model about an equilibrium."""

from __future__ import annotations

import mujoco
import numpy as np


def discrete_linearize(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    qpos0: np.ndarray,
    qvel0: np.ndarray,
    u0: np.ndarray,
    eps_q: float = 1e-5,
    eps_v: float = 1e-5,
    eps_u: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Return discrete ``(A, B)`` for state ``[qpos; qvel]`` over one ``mj_step``.

    Perturbs configuration / velocity / control about ``(qpos0, qvel0, u0)`` and
    measures the next state. Suitable for local LQR about an equilibrium.
    """
    nq, nv, nu = model.nq, model.nv, model.nu
    n = nq + nv

    def step_state(q, v, u):
        mujoco.mj_resetData(model, data)
        data.qpos[:] = q
        data.qvel[:] = v
        data.ctrl[:] = u
        mujoco.mj_forward(model, data)
        mujoco.mj_step(model, data)
        return np.concatenate([data.qpos.copy(), data.qvel.copy()])

    x0_next = step_state(qpos0, qvel0, u0)
    A = np.zeros((n, n))
    B = np.zeros((n, nu))

    for i in range(nq):
        dq = np.zeros(nq)
        dq[i] = eps_q
        xp = step_state(qpos0 + dq, qvel0, u0)
        A[:, i] = (xp - x0_next) / eps_q
    for i in range(nv):
        dv = np.zeros(nv)
        dv[i] = eps_v
        xp = step_state(qpos0, qvel0 + dv, u0)
        A[:, nq + i] = (xp - x0_next) / eps_v
    for i in range(nu):
        du = np.zeros(nu)
        du[i] = eps_u
        xp = step_state(qpos0, qvel0, u0 + du)
        B[:, i] = (xp - x0_next) / eps_u
    return A, B
