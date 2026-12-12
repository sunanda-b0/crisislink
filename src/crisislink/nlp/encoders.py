"""Frozen multilingual sentence embeddings (Phase 3, CPU-first plan D33).

The laptop has no GPU, so the encoders are not fine-tuned. Each message is encoded once
by a pretrained multilingual model, the vectors are cached in ``data/interim/embeddings/``,
and small classifiers are trained on them (``crisislink.nlp.encoder_heads``).

Pooling per model, following how each was trained:
- LaBSE: the BERT pooler output (dense + tanh on [CLS]), L2-normalised;
- every other model: mean of the last hidden layer over real tokens, L2-normalised.

Models are downloaded at the revision pinned in ``models/manifest.json``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from crisislink.common.config import Config
from crisislink.common.logging_setup import get_logger

log = get_logger(__name__)

CLS_POOLER = {"labse"}
WEIGHT_PATTERNS = ["*.json", "*.txt", "*.model", "sentencepiece*", "model.safetensors"]


def pinned_revision(cfg: Config, key: str) -> str:
    manifest = json.loads((cfg.path("models") / "manifest.json").read_text(encoding="utf-8"))
    rev = manifest["models"][key].get("revision")
    if not rev:
        raise ValueError(f"no pinned revision for {key}; run check-models")
    return rev


def download(cfg: Config, key: str) -> Path:
    """Local folder with the model's config, tokenizer and weights (pinned revision)."""
    import os

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows: copies, not links
    from huggingface_hub import list_repo_files, snapshot_download

    spec = cfg.app.model(key)
    rev = pinned_revision(cfg, key)
    token = cfg.env.hf_token or None
    files = list_repo_files(spec.id, revision=rev, token=token)
    patterns = list(WEIGHT_PATTERNS)
    if "model.safetensors" not in files:
        patterns.append("pytorch_model.bin")
    path = snapshot_download(
        spec.id,
        revision=rev,
        allow_patterns=patterns,
        cache_dir=str(cfg.path("models") / "hf"),
        token=token,
    )
    return Path(path)


class Encoder:
    def __init__(self, key: str, path: Path, max_length: int = 64, threads: int | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if threads:
            torch.set_num_threads(threads)
        self.key = key
        self.max_length = max_length
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path).eval()

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        import torch

        out = []
        # sort by length so batches pad little; restore order at the end
        order = np.argsort([len(t) for t in texts])
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch = [texts[j] for j in order[i : i + batch_size]]
                enc = self.tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                res = self.model(**enc)
                if self.key in CLS_POOLER:
                    vec = res.pooler_output
                else:
                    mask = enc["attention_mask"].unsqueeze(-1).float()
                    vec = (res.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)
                vec = torch.nn.functional.normalize(vec, dim=-1)
                out.append(vec.float().numpy())
        emb = np.concatenate(out) if out else np.zeros((0, 0), np.float32)
        restored = np.empty_like(emb)
        restored[order] = emb
        return restored


def cache_path(cfg: Config, key: str) -> Path:
    return cfg.path("data") / "interim" / "embeddings" / f"{key}.npz"


def embed_corpus(
    cfg: Config, key: str, frame: pd.DataFrame, max_length: int = 64, batch_size: int = 64
) -> dict[str, np.ndarray]:
    """Embeddings for ``frame`` (``id``, ``clean``), reusing any cached ids."""
    path = cache_path(cfg, key)
    cached: dict[str, np.ndarray] = {}
    if path.is_file():
        # closed before any save: Windows cannot replace a file that is still open
        with np.load(path, allow_pickle=False) as z:
            cached = dict(zip(z["ids"].tolist(), z["emb"], strict=True))
    todo = frame[~frame["id"].isin(cached)].drop_duplicates("id")
    if len(todo):
        enc = Encoder(key, download(cfg, key), max_length=max_length)
        t0 = time.time()
        chunk = 8192
        for i in range(0, len(todo), chunk):
            part = todo.iloc[i : i + chunk]
            vecs = enc.encode(part["clean"].tolist(), batch_size=batch_size)
            cached.update(zip(part["id"].tolist(), vecs.astype(np.float16), strict=True))
            done = min(i + chunk, len(todo))
            rate = done / max(time.time() - t0, 1e-6)
            log.info("%s: %d/%d embedded (%.0f/s)", key, done, len(todo), rate)
            _save(path, cached)  # checkpoint: a stopped run resumes here
    return cached


def _save(path: Path, cached: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = np.array(list(cached), dtype=str)
    emb = np.stack(list(cached.values())).astype(np.float16)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, ids=ids, emb=emb)
    tmp.replace(path)
