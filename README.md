# Control & Motion Planning Tutorials

Hands-on simulation tutorials for feedback control.
Algorithms live in `src/control_planning/`; runnable demos live in `tutorials/`.

> **WIP** — keep adding new controllers.

<p align="center">
  <img src="docs/images/readme_cartpole_lqr.gif" width="32%" alt="Cart-pole LQR" />
  <img src="docs/images/readme_double_cartpole.gif" width="32%" alt="Double cart-pole iLQR" />
  <img src="docs/images/readme_unicycle_compare.gif" width="32%" alt="Figure-8 MPC vs LQR" />
</p>

<p align="center">
  <sub>Cart-pole LQR · Double cart-pole iLQR → LQR · Figure-8 car (MPC vs LQR)</sub>
</p>

## Setup

Requires **Python ≥ 3.10** (3.12 recommended).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Tutorials

| Script | Topic |
|--------|--------|
| [`tutorials/altitude_control_pid.py`](tutorials/altitude_control_pid.py) | Altitude P → PD → PID (MuJoCo render) |
| [`tutorials/cartpole_lqr.py`](tutorials/cartpole_lqr.py) | Cart-pole upright LQR (MuJoCo plant, Matplotlib stick figure) |
| [`tutorials/unicycle_figure8.py`](tutorials/unicycle_figure8.py) | Figure-8 tracking: MPC / LQR / compare |
| [`tutorials/double_cartpole_ilqr.py`](tutorials/double_cartpole_ilqr.py) | Double cart-pole iLQR swing-up + LQR hold |

```bash
python tutorials/altitude_control_pid.py p    # also: pd, pid
python tutorials/cartpole_lqr.py
python tutorials/unicycle_figure8.py compare
python tutorials/double_cartpole_ilqr.py
```

## Layout

```
tutorials/                 # runnable demos
src/control_planning/      # plants, controllers, optimizers
models/simple/             # first-party MJCF
scripts/                   # make_readme_gifs.py
docs/images/               # saved figures + README GIFs
docs/notes/                # short write-ups
```

Models: [`models/MODELS.md`](models/MODELS.md).  
Note on LQR vs MPC figure-8: [`docs/notes/lqr_vs_mpc_figure8.md`](docs/notes/lqr_vs_mpc_figure8.md).

Regenerate README cover GIFs:

```bash
python scripts/make_readme_gifs.py
```

## License

MIT for this repository’s code and first-party models.
