from __future__ import annotations

import logging
import random
from pathlib import Path

from crisislink.common.logging_setup import get_logger, setup_logging
from crisislink.common.seed import set_seed


def test_log_file_has_masked_phone(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "test.log"
    setup_logging(level="INFO", log_file=log_file)
    get_logger("crisislink.test").info("help request from %s", "9845012345")
    for h in logging.getLogger().handlers:
        h.flush()
    content = log_file.read_text(encoding="utf-8")
    assert "XXXXXXXX45" in content
    assert "9845012345" not in content


def test_setup_logging_is_idempotent(tmp_path: Path) -> None:
    setup_logging(log_file=tmp_path / "a.log")
    n = len(logging.getLogger().handlers)
    setup_logging(log_file=tmp_path / "a.log")
    assert len(logging.getLogger().handlers) == n


def test_masking_can_be_disabled(tmp_path: Path) -> None:
    log_file = tmp_path / "raw.log"
    setup_logging(log_file=log_file, mask_pii=False)
    get_logger("crisislink.test").warning("9845012345")
    for h in logging.getLogger().handlers:
        h.flush()
    assert "9845012345" in log_file.read_text(encoding="utf-8")
    setup_logging()  # restore masked default for later tests


def test_set_seed_is_reproducible() -> None:
    set_seed(7)
    a = [random.random() for _ in range(3)]
    set_seed(7)
    assert a == [random.random() for _ in range(3)]
