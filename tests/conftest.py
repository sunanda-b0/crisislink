"""Shared pytest fixtures."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from crisislink.common.config import Config, find_project_root, load_config

REPO_ROOT = find_project_root(Path(__file__))


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's real .env / env vars out of tests."""
    for var in (
        "HF_TOKEN",
        "TELEGRAM_BOT_TOKEN",
        "DATABASE_URL",
        "REDIS_URL",
        "CRISISLINK_LOG_LEVEL",
        "CRISISLINK_ROOT",
    ):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def tmp_project(tmp_path: Path) -> Path:
    """A throwaway copy of the project's configs (no .env), for tests that edit config."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    shutil.copytree(
        REPO_ROOT / "configs", tmp_path / "configs", ignore=shutil.ignore_patterns("local.yaml")
    )
    return tmp_path


@pytest.fixture
def cfg(tmp_project: Path) -> Config:
    return load_config(tmp_project)
