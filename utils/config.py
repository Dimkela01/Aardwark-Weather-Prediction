"""Project path configuration.

This module defines a single place to resolve the project root and standard
subdirectories (data, models, training, evaluation, utils).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved project paths based on a root directory.

    These paths mirror the on-disk folder layout described in the project spec.
    """

    root: Path
    data: Path
    models: Path
    training: Path
    evaluation: Path
    utils: Path

    @classmethod
    def from_root(cls, root: Path | None = None) -> "ProjectPaths":
        """Create ProjectPaths from a root directory.

        If root is not provided, infer it from the utils/ directory location.
        """
        if root is None:
            # utils/ is one level below the project root.
            root = Path(__file__).resolve().parents[1]
        return cls(
            root=root,
            data=root / "data",
            models=root / "models",
            training=root / "training",
            evaluation=root / "evaluation",
            utils=root / "utils",
        )
