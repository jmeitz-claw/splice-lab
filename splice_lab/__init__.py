"""SpliceLab: Offline Multi-Agent Neural Splicing Workbench."""

from __future__ import annotations

__version__ = "1.0.0"


class SpliceLabError(Exception):
    """Base exception for SpliceLab."""


class SpliceLabInputError(SpliceLabError):
    """Raised on invalid CLI arguments, recipe config, or malformed binary inputs (exit code 2)."""


class SpliceLabGateError(SpliceLabError):
    """Raised when a compatibility or quality gate fails (exit code 1)."""


__all__ = [
    "__version__",
    "SpliceLabError",
    "SpliceLabInputError",
    "SpliceLabGateError",
]
