"""Output locations for the simulation scripts.

Paths are resolved from this file, so the scripts behave the same however
the working directory is set. Data goes to ``results/`` (gitignored) and
figures to ``figures/``; both are created on demand.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def results_path(filename: str) -> Path:
    """Return the path to ``filename`` inside ``results/``, creating the directory."""
    return _ensured(REPO_ROOT / "results") / filename


def figure_path(filename: str) -> Path:
    """Return the path to ``filename`` inside ``figures/``, creating the directory."""
    return _ensured(REPO_ROOT / "figures") / filename


def _ensured(directory: Path) -> Path:
    """Create the directory if needed and return it."""
    directory.mkdir(parents=True, exist_ok=True)
    return directory
