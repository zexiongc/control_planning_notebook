"""Repository path helpers that work from notebooks without absolute user paths."""

from __future__ import annotations

import sys
from pathlib import Path


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists() and (parent / "tutorials").exists():
            return parent
    # Fallback: src/control_planning/utils -> repo root is parents[3]
    return here.parents[3]


REPO_ROOT = _find_repo_root()
MODELS_DIR = REPO_ROOT / "models"
SIMPLE_MODELS_DIR = MODELS_DIR / "simple"
MENAGERIE_DIR = MODELS_DIR / "menagerie"


def ensure_repo_on_path() -> Path:
    """Add ``src/`` to ``sys.path`` so notebooks can ``import control_planning``."""
    src = str(REPO_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    return REPO_ROOT
