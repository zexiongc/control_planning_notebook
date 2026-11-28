# Control & Motion Planning Tutorials

Hands-on simulation tutorials for feedback control and motion planning.
Algorithms live in `src/control_planning/`; runnable demos live in `tutorials/`.

> **WIP** — keep adding new controllers & planners.

<p align="center">
  <img src="docs/images/readme_altitude_pid.gif" width="19%" alt="Altitude PID" />
  <img src="docs/images/readme_cartpole_lqr.gif" width="19%" alt="Cart-pole LQR" />
  <img src="docs/images/readme_cartpole_nmpc.gif" width="19%" alt="Cart-pole NMPC" />
  <img src="docs/images/readme_double_cartpole.gif" width="19%" alt="Double cart-pole iLQR" />
  <img src="docs/images/readme_unicycle_compare.gif" width="19%" alt="Figure-8 MPC vs LQR" />
</p>

<p align="center">
  <img src="docs/images/readme_planning_astar.gif" width="24%" alt="A*" />
  <img src="docs/images/readme_planning_rrt_star.gif" width="24%" alt="RRT*" />
  <img src="docs/images/readme_planning_rrt_connect.gif" width="24%" alt="RRT-Connect" />
  <img src="docs/images/readme_hovercraft_kinodynamic_rrt.gif" width="24%" alt="Hovercraft kinodynamic RRT" />
</p>

<p align="center">
  <img src="docs/images/readme_plan_track_unicycle.gif" width="40%" alt="Plan→track unicycle" />
  <img src="docs/images/readme_unicycle_trajopt.gif" width="40%" alt="Unicycle iLQR vs MPPI" />
</p>

<p align="center">
  <sub>Control: PID · LQR · NMPC · iLQR · MPPI · Figure-8 &nbsp;|&nbsp; Planning: A* · RRT* · RRT-Connect · Kinodynamic RRT &nbsp;|&nbsp; Plan→track · Trajopt</sub>
</p>

## Setup

Requires **Python ≥ 3.10** (3.12 recommended). Pure NumPy / Matplotlib.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Control tutorials

| Script | Topic |
|--------|--------|
| [`tutorials/altitude_control_pid.py`](tutorials/altitude_control_pid.py) | Altitude P → PD → PID |
| [`tutorials/cartpole_lqr.py`](tutorials/cartpole_lqr.py) | Cart-pole upright LQR |
| [`tutorials/cartpole_nmpc.py`](tutorials/cartpole_nmpc.py) | Cart-pole NMPC (receding iLQR) vs LQR |
| [`tutorials/unicycle_figure8.py`](tutorials/unicycle_figure8.py) | Figure-8 tracking: MPC / LQR / compare |
| [`tutorials/double_cartpole_ilqr.py`](tutorials/double_cartpole_ilqr.py) | Double cart-pole iLQR swing-up + LQR hold |
| [`tutorials/plan_track_unicycle.py`](tutorials/plan_track_unicycle.py) | A* plan → unicycle LQR / MPC track |
| [`tutorials/unicycle_trajopt.py`](tutorials/unicycle_trajopt.py) | Obstacle trajopt: iLQR vs MPPI |

```bash
python tutorials/altitude_control_pid.py p    # also: pd, pid
python tutorials/cartpole_lqr.py
python tutorials/cartpole_nmpc.py
python tutorials/unicycle_figure8.py compare
python tutorials/double_cartpole_ilqr.py
python tutorials/plan_track_unicycle.py compare
python tutorials/unicycle_trajopt.py compare
```

## Planning tutorials (2-D)

| Script | Topic |
|--------|--------|
| [`tutorials/planning_2d.py`](tutorials/planning_2d.py) | Dijkstra · A* · RRT · RRT* · RRT-Connect (+ compare) |
| [`tutorials/hovercraft_kinodynamic_rrt.py`](tutorials/hovercraft_kinodynamic_rrt.py) | Hovercraft kinodynamic RRT in a maze |

```bash
python tutorials/planning_2d.py dijkstra
python tutorials/planning_2d.py astar
python tutorials/planning_2d.py rrt
python tutorials/planning_2d.py rrt_star
python tutorials/planning_2d.py rrt_connect
python tutorials/planning_2d.py compare
python tutorials/hovercraft_kinodynamic_rrt.py
```

Matplotlib demos on shared / maze maps. Hovercraft grows a kinodynamic RRT (`[x,y,θ,v]` / `[a,ω]`), then animates tree growth and craft playback.

## Layout

```
tutorials/                 # runnable demos
src/control_planning/      # plants, controllers, planners, optimizers
scripts/                   # make_readme_gifs.py
docs/images/               # saved figures + README GIFs
docs/notes/                # short write-ups
```

Note on LQR vs MPC figure-8: [`docs/notes/lqr_vs_mpc_figure8.md`](docs/notes/lqr_vs_mpc_figure8.md).

Regenerate README cover GIFs:

```bash
python scripts/make_readme_gifs.py
```

## License

MIT for this repository’s code.
