"""Command-line entry point: ``python -m crisislink <command>``.

Commands:
    info           show the loaded configuration summary
    check-models   verify every registry model exists and pin revisions in models/manifest.json
"""

from __future__ import annotations

import argparse
import sys

from crisislink import __version__
from crisislink.common.config import get_config
from crisislink.common.logging_setup import setup_logging_from_config


def _cmd_info() -> int:
    cfg = get_config()
    app = cfg.app
    print(f"CrisisLink {__version__}")
    print(f"  project root : {cfg.root}")
    print(f"  python       : {sys.version.split()[0]}")
    print(f"  seed         : {app.seed}")
    print(f"  encoder      : {app.model(app.nlp.encoder).id}")
    print(f"  dedup embed  : {app.model(app.dedup.embedding_model).id}")
    print(f"  langid       : {app.model(app.preprocessing.langid_model).id}")
    print(f"  database     : {cfg.env.database_url}")
    print(f"  queue        : {'redis' if cfg.env.redis_url else 'in-process'}")
    print(f"  HF token set : {bool(cfg.env.hf_token)}")
    print(f"  scenarios    : {', '.join(cfg.simulation.scenarios)}")
    return 0


def _cmd_check_models() -> int:
    from crisislink.common.model_registry import check_all, format_table, write_manifest

    cfg = get_config()
    results = check_all(cfg)
    print(format_table(results))
    write_manifest(results, cfg.path("models") / "manifest.json")
    failed = [r for r in results if not r.ok and not cfg.app.models[r.key].optional]
    if failed:
        print(f"\n{len(failed)} required model(s) failed. Gated models need HF_TOKEN in .env.")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="crisislink")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="show configuration summary")
    sub.add_parser("check-models", help="verify models and write models/manifest.json")
    args = parser.parse_args(argv)

    setup_logging_from_config()
    if args.command == "info":
        return _cmd_info()
    return _cmd_check_models()


if __name__ == "__main__":
    raise SystemExit(main())
