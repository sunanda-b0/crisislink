from __future__ import annotations

import json
import urllib.error
from pathlib import Path

import pytest

from crisislink.common.config import ModelSpec
from crisislink.common.model_registry import (
    _weights_size_mb,
    check_all,
    check_model,
    format_table,
    write_manifest,
)

MB = 2**20


def fake_fetch(url, token, method):
    if method == "HEAD":
        return {"Content-Length": str(MB), "ETag": '"abc"'}
    if "missing" in url:
        raise urllib.error.HTTPError(url, 404, "not found", {}, None)
    return {
        "sha": "deadbeef" * 5,
        "gated": False,
        "siblings": [
            {"rfilename": "model.safetensors", "size": 100 * MB},
            {"rfilename": "pytorch_model.bin", "size": 100 * MB},
            {"rfilename": "onnx/model.onnx", "size": 500 * MB},
            {"rfilename": "config.json", "size": 1000},
        ],
    }


def spec(**kw) -> ModelSpec:
    base = dict(id="org/model", role="r", runtime="cpu", licence="mit")
    return ModelSpec(**(base | kw))


def test_hf_model_ok_and_safetensors_preferred() -> None:
    r = check_model("m", spec(), fetch=fake_fetch)
    assert r.ok and r.revision.startswith("deadbeef")
    assert r.size_mb == 100.0  # .bin duplicate and onnx export not counted


def test_url_model_uses_head() -> None:
    r = check_model("lid", spec(source="url", url="https://x/lid.ftz"), fetch=fake_fetch)
    assert r.ok and r.size_mb == 1.0 and r.revision == '"abc"'


def test_http_error_reported_not_raised() -> None:
    r = check_model("m", spec(id="org/missing"), fetch=fake_fetch)
    assert not r.ok and r.error == "HTTP 404"


def test_url_source_requires_url() -> None:
    with pytest.raises(ValueError):
        spec(source="url")


def test_bin_only_model_counts_bin() -> None:
    assert (
        _weights_size_mb(
            [
                {"rfilename": "pytorch_model.bin", "size": 2 * MB},
                {"rfilename": "training_args.bin", "size": 5},
            ]
        )
        == 2.0
    )


def test_check_all_and_manifest(cfg, tmp_path: Path) -> None:
    results = check_all(cfg, fetch=fake_fetch)
    assert len(results) == len(cfg.app.models)
    path = tmp_path / "manifest.json"
    write_manifest(results, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data["models"]) == set(cfg.app.models)
    assert "ok" in format_table(results)
    assert b"\r\n" not in path.read_bytes()  # LF on every OS


@pytest.mark.network
def test_live_hub_lookup() -> None:
    r = check_model(
        "minilm", spec(id="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    )
    assert r.ok, r.error
