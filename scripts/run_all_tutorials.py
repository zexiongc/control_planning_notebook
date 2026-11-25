#!/usr/bin/env python3
"""Run all current tutorials headless (smoke test)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STANDALONE = [
    ["tutorials/altitude_control_pid.py", "p", "--headless"],
    ["tutorials/altitude_control_pid.py", "pd", "--headless"],
    ["tutorials/altitude_control_pid.py", "pid", "--headless"],
    ["tutorials/cartpole_lqr.py", "--headless"],
    ["tutorials/unicycle_figure8.py", "compare", "--headless"],
    ["tutorials/double_cartpole_ilqr.py", "--headless"],
]

CONTROL_METHODS = ["lqr", "ilqr", "mppi", "quadrotor", "spacecraft"]
PLANNING_METHODS = ["bfs", "dijkstra", "astar", "rrt", "rrt_connect", "arm"]


def run(cmd: list[str]) -> int:
    print("\n" + "=" * 70)
    print("RUNNING", " ".join(cmd))
    print("=" * 70)
    return subprocess.run(cmd, cwd=str(ROOT)).returncode


def main() -> int:
    py = sys.executable
    failed: list[str] = []

    for args in STANDALONE:
        if run([py, *args]) != 0:
            failed.append(" ".join(args))

    for m in CONTROL_METHODS:
        if run([py, "tutorials/control.py", m, "--headless"]) != 0:
            failed.append(f"control:{m}")

    for m in PLANNING_METHODS:
        if run([py, "tutorials/planning.py", m, "--headless"]) != 0:
            failed.append(f"planning:{m}")

    print("\n" + "=" * 70)
    if failed:
        print("FAILED:", ", ".join(failed))
        return 1
    print("All tutorials passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
