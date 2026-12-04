"""Model version metadata and runtime git/repository provenance helpers."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any

__version__ = "0.2.0"

_PROVENANCE_CACHE: dict[str, dict[str, Any]] = {}


def _run_git(repo_root: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        return None
    return None


def get_aoba_provenance(repo_root: Path | None = None, *, refresh: bool = False) -> dict[str, Any]:
    """Return AOBA semantic version and git revision provenance with safe fallbacks."""
    root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[2]
    key = str(root)
    if not refresh and key in _PROVENANCE_CACHE:
        return dict(_PROVENANCE_CACHE[key])

    commit_full = _run_git(root, "rev-parse", "HEAD")
    commit_short = _run_git(root, "rev-parse", "--short", "HEAD")
    branch = _run_git(root, "rev-parse", "--abbrev-ref", "HEAD")
    dirty_out = _run_git(root, "status", "--porcelain", "--untracked-files=no")

    prov: dict[str, Any] = {
        "aoba_version": __version__,
        "git_commit": commit_full if commit_full else "unknown",
        "git_commit_short": commit_short if commit_short else "unknown",
        "git_branch": branch if branch else "unknown",
        "git_dirty": bool(dirty_out) if dirty_out is not None else False,
    }
    _PROVENANCE_CACHE[key] = prov
    return dict(prov)
