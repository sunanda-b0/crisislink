from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from crisislink.common.config import deep_merge, find_project_root, load_config


def _edit_yaml(path: Path, fn) -> None:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


def test_repo_config_loads(repo_root: Path) -> None:
    cfg = load_config(repo_root)
    assert cfg.app.seed == 42
    assert cfg.app.model(cfg.app.nlp.encoder).id == "google/muril-base-cased"


def test_dedup_default_is_minilm_and_labse_is_available(cfg) -> None:
    assert cfg.app.dedup.embedding_model == "minilm"
    assert "labse" in cfg.app.models


def test_paths_are_absolute_and_under_root(cfg, tmp_project: Path) -> None:
    for name in ("data", "models", "logs", "results"):
        p = cfg.path(name)
        assert p.is_absolute()
        assert tmp_project.resolve() in p.parents


def test_find_project_root_from_subfolder(repo_root: Path) -> None:
    assert find_project_root(repo_root / "src" / "crisislink") == repo_root


def test_env_root_override(monkeypatch, tmp_project: Path) -> None:
    monkeypatch.setenv("CRISISLINK_ROOT", str(tmp_project))
    assert find_project_root() == tmp_project.resolve()


def test_unknown_model_key_rejected(tmp_project: Path) -> None:
    _edit_yaml(
        tmp_project / "configs/default.yaml",
        lambda d: d["dedup"].update(embedding_model="does_not_exist"),
    )
    with pytest.raises(ValidationError, match="unknown model keys"):
        load_config(tmp_project)


def test_typo_in_yaml_key_rejected(tmp_project: Path) -> None:
    _edit_yaml(tmp_project / "configs/default.yaml", lambda d: d.update(sed=1))
    with pytest.raises(ValidationError):
        load_config(tmp_project)


def test_priority_weights_must_sum_to_one(tmp_project: Path) -> None:
    _edit_yaml(tmp_project / "configs/priority.yaml", lambda d: d["weights"].update(urgency=0.9))
    with pytest.raises(ValidationError, match="sum to 1.0"):
        load_config(tmp_project)


def test_scenario_with_unknown_vehicle_type_rejected(tmp_project: Path) -> None:
    def add_bad(d):
        d["scenarios"]["bengaluru_small"]["teams"]["helicopter"] = 1

    _edit_yaml(tmp_project / "configs/simulation.yaml", add_bad)
    with pytest.raises(ValueError, match="unknown vehicle types"):
        load_config(tmp_project)


def test_local_yaml_overrides_default(tmp_project: Path) -> None:
    (tmp_project / "configs/local.yaml").write_text("seed: 123\n", encoding="utf-8")
    assert load_config(tmp_project).app.seed == 123


def test_env_file_is_read(tmp_project: Path) -> None:
    (tmp_project / ".env").write_text(
        "HF_TOKEN=hf_test\nCRISISLINK_LOG_LEVEL=DEBUG\n", encoding="utf-8"
    )
    cfg = load_config(tmp_project)
    assert cfg.env.hf_token == "hf_test"
    assert cfg.app.logging.level == "DEBUG"


def test_defaults_without_env(cfg) -> None:
    assert cfg.env.hf_token is None
    assert cfg.env.redis_url is None
    assert cfg.env.database_url.startswith("sqlite")


def test_deep_merge() -> None:
    base = {"a": 1, "b": {"c": 2, "d": 3}}
    assert deep_merge(base, {"b": {"c": 9}}) == {"a": 1, "b": {"c": 9, "d": 3}}
    assert base["b"]["c"] == 2  # input not mutated
