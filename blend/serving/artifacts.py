"""Read-only local artifact resolution."""

from __future__ import annotations

from pathlib import Path

from ..errors import BlendError


class ArtifactNotFoundError(BlendError):
    """A required model or data artifact is unavailable."""


class LocalArtifactStore:
    def __init__(self, root: Path | str) -> None:
        self._root = Path(root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    def path_for(self, artifact_name: str) -> Path:
        if not artifact_name or Path(artifact_name).is_absolute():
            raise ValueError("artifact_name must be a relative non-empty path")
        candidate = (self._root / artifact_name).resolve()
        if self._root not in candidate.parents:
            raise ValueError("artifact path escapes the artifact root")
        if not candidate.is_file():
            raise ArtifactNotFoundError(f"artifact does not exist: {artifact_name}")
        return candidate
