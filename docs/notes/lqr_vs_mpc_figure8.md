# Why discrete LQR can outperform finite-horizon linear MPC on figure-8 tracking

**Demo:** `python tutorials/unicycle_figure8.py compare`  
**Figure:** [`docs/images/lqr_vs_mpc_figure8_analysis.png`](../images/lqr_vs_mpc_figure8_analysis.png)

## Observation

With a **large initial pose offset**, the same unicycle plant, the same LTV linearization about the reference, and the **same** stage weights \(Q\) and \(R\),

| Controller | mean \(\lvert e_{xy}\rvert\) | max \(\lvert e_{xy}\rvert\) | final \(\lvert e_{xy}\rvert\) |
|---|---:|---:|---:|
| Linear MPC (\(N=18\)) | **0.048 m** | 0.308 m | 0.018 m |
| Discrete LQR | **0.030 m** | 0.308 m | 0.017 m |

LQR recovers onto the figure-8 sooner and with less path overshoot. Heading also locks onto \(\theta_{\mathrm{ref}}\) faster. This is expected in this setup — it does **not** mean “MPC is worse in general.”

## Plant and error coordinates

Unicycle kinematics (world frame):

\[
\dot x = v\cos\theta,\qquad
\dot y = v\sin\theta,\qquad
\dot\theta = \omega.
\]

Reference \((x_r,u_r)\) with \(u_r=(v_r,\omega_r)\). Tracking error

\[
e =
\begin{bmatrix}
x-x_r\\ y-y_r\\ \mathrm{wrap}(\theta-\theta_r)
\end{bmatrix},\qquad
\delta u = u - u_r.
\]

At each step we Euler-discretize the linearization about \((x_r,u_r)\):

\[
e_{k+1} \approx A_k e_k + B_k\,\delta u_k
\]

with \(A_k,B_k\) depending on \(\theta_r(k)\) and \(v_r(k)\) (**LTV**).

## What LQR solves

Infinite-horizon discrete LQR for the **current** \((A_k,B_k)\):

\[
\min_{\{\delta u_t\}}
\sum_{t=0}^{\infty}
\bigl(
e_t^\top Q e_t + \delta u_t^\top R\,\delta u_t
\bigr)
\quad\text{s.t.}\quad
e_{t+1}=A_k e_t + B_k\delta u_t.
\]

The DARE yields \(P_k\) and gain \(K_k\), then

\[
\delta u_k = -K_k e_k,\qquad
u_k=\mathrm{clip}(u_r(k)+\delta u_k).
\]

So LQR is **infinite-horizon** optimal for the frozen LTV snapshot (then we re-linearize next step).

## What linear MPC solves

Finite horizon \(N\) (here \(N=18\)) with **explicit** box constraints on absolute \(u\):

\[
\begin{aligned}
\min_{\delta U}
&\quad
\sum_{t=0}^{N-1}
\bigl(e_t^\top Q e_t + \delta u_t^\top R\,\delta u_t\bigr)
+ e_N^\top Q_f e_N \\
\text{s.t.}
&\quad e_{t+1}=A_k e_t + B_k\delta u_t,\\
&\quad u_{\min}-u_r \le \delta u_t \le u_{\max}-u_r.
\end{aligned}
\]

Only the first \(\delta u_0\) is applied (receding horizon).

## Why LQR wins here

1. **Constraints are mostly inactive.**  
   Nominal \(v_r\approx 0.35\) sits well inside \(v\in[0.05,0.55]\) and \(\omega\in[-1.4,1.4]\). When the QP bounds rarely bind, constrained MPC reduces to finite-horizon LQ.

2. **Finite vs infinite horizon.**  
   Under matching models and inactive constraints, as \(N\to\infty\) (and \(Q_f\) consistent with the DARE), MPC \(\to\) LQR. For small \(N\), MPC is **myopic**: from a large initial \(e_0\), it underweights late-path cost and takes a wider recovery arc (visible in the XY panel).

3. **No model mismatch / disturbance.**  
   MPC’s usual advantages (constraint foresight, disturbance rejection with a longer preview) are not stressed. The comparison is mainly **short-horizon LQ vs infinite-horizon LQ**.

Schematically (constraints off):

\[
\underbrace{\text{finite-horizon MPC}}_{N=18}
\;\approx\;
\text{truncated LQ}
\;\preceq\;
\underbrace{\text{infinite-horizon LQR}}_{\text{DARE}}.
\]

## When MPC should look better

- Tighten \(u\) so saturation happens often on the 8 (LQR clips after the fact; MPC plans around the bound).
- Add state / obstacle constraints.
- Increase \(N\) (or set \(Q_f=P_{\mathrm{DARE}}\)) to close the gap to LQR when unconstrained.

## Takeaway

In this notebook’s figure-8 compare, **LQR tracking better than linear MPC is normal**: same LTV model, same \(Q,R\), loose input limits, perfect model match → infinite-horizon LQR is the stronger regulator; short-horizon MPC is a truncated cousin unless constraints or a longer horizon change the game.
