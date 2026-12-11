"""Phase 0 integration test: the CLI and evaluation entry point run end to end."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


def _run(args: list[str], cwd: Path, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=cwd,
        timeout=120,
        env={**os.environ, "PYTHONIOENCODING": "utf-8", **env},
    )


def test_cli_info_runs_from_outside_repo(repo_root: Path, tmp_path: Path) -> None:
    proc = _run(["-m", "crisislink", "info"], cwd=tmp_path, CRISISLINK_ROOT=str(repo_root))
    assert proc.returncode == 0, proc.stderr
    assert "google/muril-base-cased" in proc.stdout
    assert "paraphrase-multilingual-MiniLM-L12-v2" in proc.stdout


def test_evaluation_entry_point_lists_steps(repo_root: Path) -> None:
    proc = _run([str(repo_root / "evaluation" / "run_all.py"), "--list"], cwd=repo_root)
    assert proc.returncode == 0, proc.stderr
