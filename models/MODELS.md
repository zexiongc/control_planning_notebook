# Robot and scene models

## First-party MJCF (`models/simple/`)

| File | Used by | Notes |
|------|---------|-------|
| `cartpole.xml` | `cartpole_lqr.py` | Cart + pole; angle `0` is upright (+z) |
| `planar_quadrotor.xml` | `altitude_control_pid.py` | Planar x–z, two thrusters |

All first-party models are MIT-licensed with this repository.

Plants used by figure-8 and double cart-pole live as NumPy models in
`src/control_planning/` (no MJCF required).
