"""Logging setup: console + rotating file, with personal data masked in every record.

Call :func:`setup_logging` once at program start, then use
``get_logger(__name__)`` in modules.
"""

from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path

from crisislink.common.privacy import mask_text

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_HANDLER_TAG = "_crisislink_handler"


class PIIMaskingFilter(logging.Filter):
    """Replace the record's message with a masked version (phones, emails)."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = mask_text(record.getMessage())
        record.args = None
        if record.exc_text:
            record.exc_text = mask_text(record.exc_text)
        return True


def setup_logging(
    level: str = "INFO",
    log_file: Path | None = None,
    mask_pii: bool = True,
    max_bytes: int = 5_000_000,
    backup_count: int = 3,
) -> None:
    """Configure the root logger. Safe to call more than once (replaces our handlers)."""
    root = logging.getLogger()
    root.setLevel(level.upper())
    for h in list(root.handlers):
        if getattr(h, _HANDLER_TAG, False):
            root.removeHandler(h)
            h.close()

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            logging.handlers.RotatingFileHandler(
                log_file, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
            )
        )
    for h in handlers:
        h.setFormatter(logging.Formatter(_FORMAT))
        if mask_pii:
            h.addFilter(PIIMaskingFilter())
        setattr(h, _HANDLER_TAG, True)
        root.addHandler(h)


def setup_logging_from_config() -> None:
    """Configure logging using ``configs/default.yaml`` values."""
    from crisislink.common.config import get_config

    cfg = get_config()
    lc = cfg.app.logging
    setup_logging(
        level=lc.level,
        log_file=cfg.path("logs") / lc.file,
        mask_pii=lc.mask_pii,
        max_bytes=lc.max_bytes,
        backup_count=lc.backup_count,
    )


def get_logger(name: str) -> logging.Logger:
    """Return a module logger (``get_logger(__name__)``)."""
    return logging.getLogger(name)
