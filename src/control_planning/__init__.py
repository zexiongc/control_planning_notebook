"""Shared simulation utilities for the control-planning notebooks."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("control-planning-notebooks")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.1.0"

__all__ = ["__version__"]
