from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest

from crisislink.common.config import DatasetFile
from crisislink.data.fetch import ChecksumError, fetch_datasets, fetch_file, sha256_file

PAYLOAD = b"tweet_text,class_label\n"
GOOD = hashlib.sha256(PAYLOAD).hexdigest()


def opener_for(payload: bytes, calls: list[str] | None = None):
    def _open(url: str):
        if calls is not None:
            calls.append(url)
        return io.BytesIO(payload)

    return _open


def spec(sha: str = GOOD, path: str = "ds/file.csv") -> DatasetFile:
    return DatasetFile(url="https://example.org/file.csv", path=path, sha256=sha)


def test_downloads_and_verifies(tmp_path: Path) -> None:
    dest = fetch_file(spec(), tmp_path, opener=opener_for(PAYLOAD))
    assert dest.read_bytes() == PAYLOAD
    assert sha256_file(dest) == GOOD
    assert not list(tmp_path.rglob("*.part"))


def test_skips_download_when_present_and_valid(tmp_path: Path) -> None:
    calls: list[str] = []
    fetch_file(spec(), tmp_path, opener=opener_for(PAYLOAD, calls))
    fetch_file(spec(), tmp_path, opener=opener_for(PAYLOAD, calls))
    assert len(calls) == 1


def test_redownloads_corrupt_file(tmp_path: Path) -> None:
    (tmp_path / "ds").mkdir()
    (tmp_path / "ds" / "file.csv").write_bytes(b"corrupt")
    calls: list[str] = []
    dest = fetch_file(spec(), tmp_path, opener=opener_for(PAYLOAD, calls))
    assert calls and dest.read_bytes() == PAYLOAD


def test_checksum_mismatch_raises_and_leaves_nothing(tmp_path: Path) -> None:
    with pytest.raises(ChecksumError, match="expected sha256"):
        fetch_file(spec(sha="0" * 64), tmp_path, opener=opener_for(PAYLOAD))
    assert not list(tmp_path.rglob("file.csv*"))


def test_path_cannot_escape_raw_dir(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes"):
        fetch_file(spec(path="../outside.csv"), tmp_path, opener=opener_for(PAYLOAD))


def test_unknown_dataset_name(cfg) -> None:
    with pytest.raises(KeyError, match="unknown datasets"):
        fetch_datasets(cfg, ["nope"], opener=opener_for(PAYLOAD))


def test_config_pins_every_dataset_file(cfg) -> None:
    assert {"humaid", "crisislext26"} <= set(cfg.app.datasets)
    for ds in cfg.app.datasets.values():
        for f in ds.files:
            assert len(f.sha256) == 64
            assert "/main/" not in f.url and "/master/" not in f.url  # pinned, not a branch
