"""Discrete prediction models."""

from .altitude import AltitudePlant
from .cartpole import CartPole
from .diff_drive import DiffDriveKinematics

__all__ = [
    "AltitudePlant",
    "CartPole",
    "DiffDriveKinematics",
]
