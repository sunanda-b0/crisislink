"""Check that every model in the registry exists, and pin its revision.

``python -m crisislink check-models`` queries the Hugging Face Hub API (and HEADs
direct-URL models), then writes ``models/manifest.json`` with the commit hash and
size of each model. Later phases load models at the pinned revision, so results stay
reproducible even if a model is updated upstream.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from crisislink.common.config import Config, ModelSpec
from crisislink.common.logging_setup import get_logger

log = get_logger(__name__)

HF_API = "https://huggingface.co/api/models/{id}?blobs=true"
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".ftz")
# Alternative export formats we do not download; ignored when summing weight sizes.
SKIP_PREFIXES = ("onnx/", "openvino/", "tf_", "flax_", "rust_", "coreml/")


@dataclass
class ModelCheck:
    """Result of checking one registry entry."""

    key: str
    id: str
    runtime: str
    ok: bool
    revision: str | None = None
    size_mb: float | None = None
    gated: bool | str | None = None
    error: str | None = None


Fetcher = Callable[[str, str | None, str], Any]


def _http_fetch(url: str, token: str | None, method: str = "GET") -> Any:
    """GET JSON (or HEAD → headers dict) with an optional bearer token."""
    req = urllib.request.Request(url, method=method, headers={"User-Agent": "crisislink"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 (fixed https URLs)
        if method == "HEAD":
            return dict(resp.headers)
        return json.loads(resp.read().decode("utf-8"))


def _weights_size_mb(siblings: list[dict[str, Any]]) -> float | None:
    """Sum sizes of the weight files we would actually download.

    If both ``.safetensors`` and ``.bin`` exist, only the safetensors files are counted.
    """
    files = [
        s
        for s in siblings
        if s.get("rfilename", "").endswith(WEIGHT_SUFFIXES)
        and not s["rfilename"].startswith(SKIP_PREFIXES)
        and "training_args" not in s["rfilename"]
        and s.get("size")
    ]
    if any(f["rfilename"].endswith(".safetensors") for f in files):
        files = [f for f in files if not f["rfilename"].endswith(".bin")]
    if not files:
        return None
    return round(sum(f["size"] for f in files) / 2**20, 1)


def check_model(
    key: str, spec: ModelSpec, token: str | None = None, fetch: Fetcher = _http_fetch
) -> ModelCheck:
    """Check one model; never raises (errors are returned in ``ModelCheck.error``)."""
    result = ModelCheck(key=key, id=spec.id, runtime=spec.runtime, ok=False)
    try:
        if spec.source == "url":
            headers = fetch(spec.url or "", None, "HEAD")
            length = headers.get("Content-Length") or headers.get("content-length")
            result.size_mb = round(int(length) / 2**20, 2) if length else None
            result.revision = headers.get("ETag") or headers.get("etag")
        else:
            info = fetch(HF_API.format(id=spec.id), token, "GET")
            result.revision = info.get("sha")
            result.gated = info.get("gated")
            result.size_mb = _weights_size_mb(info.get("siblings", []))
        result.ok = True
    except urllib.error.HTTPError as exc:
        result.error = f"HTTP {exc.code}"
    except Exception as exc:  # network down, bad JSON, ...
        result.error = f"{type(exc).__name__}: {exc}"
    return result


def check_all(cfg: Config, fetch: Fetcher = _http_fetch) -> list[ModelCheck]:
    """Check every model in ``cfg.app.models``."""
    token = cfg.env.hf_token or None
    return [check_model(k, s, token, fetch) for k, s in cfg.app.models.items()]


def write_manifest(results: list[ModelCheck], path: Path) -> None:
    """Write ``models/manifest.json`` (only successfully checked models are pinned)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "models": {r.key: asdict(r) for r in results},
    }
    # newline="\n": identical bytes on Windows and Linux, so the manifest diffs cleanly.
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    log.info("wrote %s", path)


def format_table(results: list[ModelCheck]) -> str:
    """Plain-text table for the console."""
    rows = [("key", "model id", "runtime", "size MB", "revision", "status")]
    for r in results:
        status = "ok" if r.ok else f"FAIL ({r.error})"
        size = f"{r.size_mb:g}" if r.size_mb is not None else "-"
        rev = (r.revision or "-").strip('"')[:12]
        rows.append((r.key, r.id, r.runtime, size, rev, status))
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) for row in rows
    )
