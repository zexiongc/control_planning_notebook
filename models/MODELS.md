# Robot and scene models

## First-party MJCF (`models/simple/`)

| File | Used by | Notes |
|------|---------|-------|
| `slider.xml` | `control.py` LQR | 1-D sliding mass, force actuator |
| `cartpole.xml` | `cartpole_lqr.py` | Cart + pole; angle `0` is upright (+z) |
| `point_robot.xml` | planning reference | Planar point + baked obstacles |
| `plane_point.xml` | `planning.py` / control playback | Empty plane + planar point |
| `diff_drive.xml` | optional | Two-wheel freejoint + velocity actuators |
| `diff_drive_planar.xml` | `control.py` iLQR / MPPI playback | Planar (x, y, yaw) chassis |
| `planar_quadrotor.xml` | `control.py` quadrotor | Planar x–z, two thrusters |
| `spacecraft.xml` | `control.py` spacecraft | Free rigid body, body-frame torques |
| `planar_arm_2dof.xml` | `planning.py` arm fallback | 2-DOF planar arm if Panda missing |

All first-party models are MIT-licensed with this repository.

## Third-party (downloaded, not in git)

```bash
python scripts/download_models.py
```

| Local path | Upstream | License |
|------------|----------|---------|
| `models/menagerie/franka_emika_panda/` | [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) | Apache-2.0 |

If Menagerie download fails, `planning.py arm` falls back to `planar_arm_2dof.xml`.

Planners / optimizers use NumPy prediction models in `src/control_planning/`.
MuJoCo MJCF is for closed-loop execution or kinematic playback.
