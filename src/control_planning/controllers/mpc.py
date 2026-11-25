"""Linear finite-horizon MPC with box input constraints, solved as a QP."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import osqp
from scipy import sparse


@dataclass
class LinearMPC:
    """Discrete linear MPC: regulate or track with ``u_min <= u <= u_max``.

    Prediction model: ``x_{k+1} = A x_k + B u_k``.
    Cost: ``sum_{k=0}^{N-1} (e_k' Q e_k + u_k' R u_k) + e_N' Qf e_N``
    where ``e_k = x_k - x_ref_k``.

    Solver: OSQP on a condensed QP in the stacked input ``U``.
    """

    A: np.ndarray
    B: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    N: int = 20
    Qf: np.ndarray | None = None
    u_min: float | np.ndarray | None = None
    u_max: float | np.ndarray | None = None

    def __post_init__(self) -> None:
        self.A = np.asarray(self.A, dtype=float)
        self.B = np.asarray(self.B, dtype=float)
        self.Q = np.asarray(self.Q, dtype=float)
        self.R = np.asarray(self.R, dtype=float)
        self.n = self.A.shape[0]
        self.m = self.B.shape[1]
        if self.Qf is None:
            self.Qf = self.Q.copy()
        self._build_prediction_matrices()

    def _build_prediction_matrices(self) -> None:
        n, m, N = self.n, self.m, self.N
        # X = [x_1; ...; x_N] = Sx x0 + Su U,  U = [u_0; ...; u_{N-1}]
        Sx = np.zeros((N * n, n))
        Su = np.zeros((N * n, N * m))
        A_powers = [np.eye(n)]
        for _ in range(N):
            A_powers.append(self.A @ A_powers[-1])
        for k in range(N):
            Sx[k * n : (k + 1) * n] = A_powers[k + 1]
            for j in range(k + 1):
                Su[k * n : (k + 1) * n, j * m : (j + 1) * m] = A_powers[k - j] @ self.B

        Qbar = np.zeros((N * n, N * n))
        for k in range(N - 1):
            Qbar[k * n : (k + 1) * n, k * n : (k + 1) * n] = self.Q
        Qbar[(N - 1) * n :, (N - 1) * n :] = self.Qf
        Rbar = np.kron(np.eye(N), self.R)

        self._Sx = Sx
        self._Su = Su
        self._Qbar = Qbar
        # Cost without refs: (Sx x0 + Su U)' Qbar (...) + U' Rbar U
        # = U' H U + 2 g0' U + const with H = Su' Qbar Su + Rbar
        self._H = Su.T @ Qbar @ Su + Rbar
        self._H = 0.5 * (self._H + self._H.T)

        if self.u_min is None:
            self._umin = -np.inf * np.ones(N * m)
        else:
            self._umin = np.broadcast_to(np.asarray(self.u_min, dtype=float), (m,)).repeat(N)
            # Correct stacking: each step has m bounds
            base = np.broadcast_to(np.asarray(self.u_min, dtype=float).reshape(-1), (m,))
            self._umin = np.tile(base, N)

        if self.u_max is None:
            self._umax = np.inf * np.ones(N * m)
        else:
            base = np.broadcast_to(np.asarray(self.u_max, dtype=float).reshape(-1), (m,))
            self._umax = np.tile(base, N)

        self._A_constraint = sparse.eye(N * m, format="csc")

    def solve(
        self,
        x0: np.ndarray,
        x_ref: np.ndarray | None = None,
        warm_start: np.ndarray | None = None,
    ) -> np.ndarray:
        """Solve MPC and return the full input sequence ``(N, m)``."""
        x0 = np.asarray(x0, dtype=float).reshape(-1)
        N, n, m = self.N, self.n, self.m
        if x_ref is None:
            Xref = np.zeros(N * n)
        else:
            x_ref = np.asarray(x_ref, dtype=float)
            if x_ref.ndim == 1:
                Xref = np.tile(x_ref, N)
            elif x_ref.shape[0] == N + 1:
                Xref = x_ref[1:].reshape(-1)
            elif x_ref.shape[0] == N:
                Xref = x_ref.reshape(-1)
            else:
                raise ValueError(f"x_ref length must be N or N+1, got {x_ref.shape[0]}")

        # Desired: minimize U' H U + 2 (Su' Qbar (Sx x0 - Xref))' U
        # OSQP: 0.5 U' P U + q' U  ⇒  P = 2 H,  q = 2 Su' Qbar (Sx x0 - Xref)
        residual = self._Sx @ x0 - Xref
        P = sparse.csc_matrix(2.0 * self._H)
        q = 2.0 * (self._Su.T @ self._Qbar @ residual)

        solver = osqp.OSQP()
        solver.setup(
            P=P,
            q=q,
            A=self._A_constraint,
            l=self._umin,
            u=self._umax,
            verbose=False,
            polish=False,
            eps_abs=1e-6,
            eps_rel=1e-6,
        )
        if warm_start is not None:
            solver.warm_start(x=np.asarray(warm_start, dtype=float).reshape(-1))
        result = solver.solve()
        if result.info.status_val not in (1, 2) or result.x is None:
            try:
                U = -np.linalg.solve(self._H, 0.5 * q)
            except np.linalg.LinAlgError:
                U = np.zeros(N * m)
            U = np.clip(U, self._umin, self._umax)
        else:
            U = result.x
        return np.asarray(U, dtype=float).reshape(N, m)

    def apply(self, x0: np.ndarray, x_ref: np.ndarray | None = None) -> np.ndarray:
        """Return only the first control ``u_0`` (receding horizon)."""
        return self.solve(x0, x_ref=x_ref)[0]
