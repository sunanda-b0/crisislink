"""Download the public datasets listed under ``datasets:`` in ``configs/default.yaml``.

Every file is pinned by SHA-256. A file already on disk with the right checksum is not
downloaded again. A download with the wrong checksum is deleted and reported as an error,
so a changed upstream file can never silently change the results.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

from crisislink.common.config import Config, DatasetFile
from crisislink.common.logging_setup import get_logger

log = get_logger(__name__)

USER_AGENT = "crisislink-data-fetch/0.1"
Opener = Callable[[str], BinaryIO]


class ChecksumError(RuntimeError):
    """A downloaded file does not match its pinned SHA-256."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _http_open(url: str) -> BinaryIO:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(req, timeout=120)  # URLs come from config only


def fetch_file(
    spec: DatasetFile, raw_dir: Path, *, force: bool = False, opener: Opener = _http_open
) -> Path:
    """Download one file into ``raw_dir / spec.path`` and verify its checksum."""
    dest = (raw_dir / spec.path).resolve()
    if not dest.is_relative_to(raw_dir.resolve()):
        raise ValueError(f"dataset path escapes data/raw: {spec.path}")
    if dest.is_file() and not force:
        if sha256_file(dest) == spec.sha256:
            log.info("present, checksum ok: %s", spec.path)
            return dest
        log.warning("checksum mismatch for existing %s; downloading again", spec.path)

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    log.info("downloading %s", spec.url)
    with opener(spec.url) as src, part.open("wb") as out:
        shutil.copyfileobj(src, out)
    actual = sha256_file(part)
    if actual != spec.sha256:
        part.unlink()
        raise ChecksumError(
            f"{spec.path}: expected sha256 {spec.sha256}, got {actual}. The upstream file "
            "changed; check it and update the pin in configs/default.yaml."
        )
    part.replace(dest)
    log.info("saved %s (%.1f MB)", spec.path, dest.stat().st_size / 2**20)
    return dest


def fetch_datasets(
    cfg: Config,
    names: list[str] | None = None,
    *,
    force: bool = False,
    opener: Opener = _http_open,
) -> list[Path]:
    """Download the named datasets (all when ``names`` is None). Returns the file paths."""
    available = cfg.app.datasets
    names = names or list(available)
    unknown = [n for n in names if n not in available]
    if unknown:
        raise KeyError(f"unknown datasets {unknown}; available: {list(available)}")
    raw_dir = cfg.path("data") / "raw"
    paths = []
    for name in names:
        spec = available[name]
        log.info("dataset %s (%s, licence %s)", name, spec.homepage, spec.licence)
        paths += [fetch_file(f, raw_dir, force=force, opener=opener) for f in spec.files]
    return paths
