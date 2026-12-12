"""Command-line entry point: ``python -m crisislink <command>``.

Commands:
    info           show the loaded configuration summary
    check-models   verify every registry model exists and pin revisions in models/manifest.json
    fetch-data     download the public datasets into data/raw/ (checksums verified)
    prepare-data   build data/processed/public.parquet from the raw datasets
    make-writer-packs  split the gold-set scenario cards into one sheet per writer
    collect-gold   merge returned writer sheets into data/gold/gold_messages.csv
    prepare-multilingual  language of every public row + real non-English test messages
    make-check-sheets     blind label-check sheets for two checkers
    check-agreement       merge returned check sheets: final labels and Cohen's kappa
    gold-labels-from-cards  gold labels from the scenario cards, marked unverified (D29)
    single-check    one blind checker vs the card labels (D30)
    premark-entities      rule marks for the gold messages, to be checked (D32)
    entities-from-check   apply the entity check -> data/gold/entities.csv (D32)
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


def _cmd_fetch_data(names: list[str], force: bool) -> int:
    from crisislink.data.fetch import fetch_datasets

    paths = fetch_datasets(get_config(), names or None, force=force)
    print(f"{len(paths)} file(s) ready in data/raw/")
    return 0


def _cmd_prepare_data() -> int:
    from crisislink.data.public import prepare_public

    path = prepare_public(get_config())
    print(f"wrote {path}")
    return 0


def _gold_dir():
    return get_config().path("data") / "gold"


def _cmd_make_writer_packs(writers: list[str], seed: int | None) -> int:
    from crisislink.data.gold import assign_packs, load_cards, write_packs

    cfg = get_config()
    cards = load_cards(_gold_dir() / "scenario_cards.csv", cfg.label_mapping.categories)
    assignment = assign_packs(cards, writers, cfg.app.seed if seed is None else seed)
    paths = write_packs(assignment, _gold_dir() / "packs")
    for writer, n in assignment.groupby("writer_id", sort=False).size().items():
        print(f"  {writer}: {n} messages")
    print(f"wrote {len(paths)} writer sheets to {_gold_dir() / 'packs'}")
    return 0


def _cmd_collect_gold() -> int:
    import json

    import pandas as pd

    from crisislink.data.gold import collect, load_cards, summary

    cfg = get_config()
    gold_dir = _gold_dir()
    cards = load_cards(gold_dir / "scenario_cards.csv", cfg.label_mapping.categories)
    assignment = pd.read_csv(gold_dir / "packs" / "assignment.csv", dtype=str)
    gold, problems = collect(gold_dir / "returned", cards, assignment)
    gold.to_csv(gold_dir / "gold_messages.csv", index=False, encoding="utf-8")
    for p in problems:
        print(f"  ! {p}")
    print(json.dumps(summary(gold), indent=2, ensure_ascii=False))
    print(f"wrote {gold_dir / 'gold_messages.csv'}")
    return 0


def _cmd_prepare_multilingual() -> int:
    import json

    from crisislink.data.multilingual import prepare_multilingual

    path = prepare_multilingual(get_config())
    report = json.loads((path.parent / "multilingual_report.json").read_text(encoding="utf-8"))
    print(json.dumps(report["by_source_split_lang"], indent=2))
    print(f"wrote {path} ({report['rows']} rows)")
    return 0


def _cmd_make_check_sheets(checkers: list[str], seed: int | None) -> int:
    from crisislink.data.check import load_gold_messages, make_check_sheets
    from crisislink.data.gold import load_cards

    cfg = get_config()
    cards = load_cards(_gold_dir() / "scenario_cards.csv", cfg.label_mapping.categories)
    msgs = load_gold_messages(_gold_dir(), cards)
    paths = make_check_sheets(
        msgs, checkers, _gold_dir() / "check", cfg.app.seed if seed is None else seed
    )
    print(f"wrote {len(paths)} check sheets ({len(msgs)} messages each) to {_gold_dir() / 'check'}")
    return 0


def _cmd_check_agreement() -> int:
    import json

    from crisislink.data.check import (
        agreement,
        load_gold_messages,
        read_returned_checks,
        write_agreement,
    )
    from crisislink.data.gold import load_cards

    cfg = get_config()
    cats = cfg.label_mapping.categories
    cards = load_cards(_gold_dir() / "scenario_cards.csv", cats)
    msgs = load_gold_messages(_gold_dir(), cards)
    sheets, problems = read_returned_checks(_gold_dir() / "check" / "returned", cats)
    for p in problems:
        print(f"  ! {p}")
    out, report = agreement(msgs, sheets)
    path = write_agreement(out, report, _gold_dir(), cfg.path("results"))
    print(json.dumps(report, indent=2))
    print(f"wrote {path}")
    return 0


def _cmd_gold_labels_from_cards() -> int:
    from crisislink.data.check import card_labels, load_gold_messages
    from crisislink.data.gold import load_cards

    cfg = get_config()
    cards = load_cards(_gold_dir() / "scenario_cards.csv", cfg.label_mapping.categories)
    out = card_labels(load_gold_messages(_gold_dir(), cards))
    path = _gold_dir() / "gold_labels.csv"
    out.to_csv(path, index=False, encoding="utf-8")
    print(out.groupby(["actionable", "category"]).size().to_string())
    print(f"wrote {path} ({len(out)} messages, label_status = card_unverified)")
    return 0


def _cmd_single_check() -> int:
    import json

    from crisislink.data.check import load_gold_messages, read_single_check, single_check
    from crisislink.data.gold import load_cards

    cfg = get_config()
    cats = cfg.label_mapping.categories
    cards = load_cards(_gold_dir() / "scenario_cards.csv", cats)
    msgs = load_gold_messages(_gold_dir(), cards)
    answers = read_single_check(_gold_dir() / "check" / "single_check.csv", cats)
    out, report = single_check(msgs, answers)
    path = _gold_dir() / "gold_labels.csv"
    out.to_csv(path, index=False, encoding="utf-8")
    results = cfg.path("results")
    results.mkdir(parents=True, exist_ok=True)
    (results / "gold_agreement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {path}")
    return 0


def _gold_messages():
    import pandas as pd

    return pd.read_csv(_gold_dir() / "team_messages.csv", dtype=str, keep_default_na=False)


def _cmd_premark_entities() -> int:
    from crisislink.data.entities import premark

    cfg = get_config()
    marks = premark(_gold_messages(), cfg.path("data") / "gazetteer" / "aliases.csv")
    path = _gold_dir() / "entities_premarked.csv"
    marks.to_csv(path, index=False, encoding="utf-8")
    print(marks["type"].value_counts().to_string())
    print(f"wrote {path} ({len(marks)} marks)")
    return 0


def _cmd_entities_from_check() -> int:
    import json

    import pandas as pd

    from crisislink.data.entities import apply_check, read_entity_check

    cfg = get_config()
    marks = pd.read_csv(
        _gold_dir() / "entities_premarked.csv", dtype={"text": str}, keep_default_na=False
    )
    check = read_entity_check(_gold_dir() / "check" / "entity_check.csv")
    out, report = apply_check(_gold_messages(), marks, check)
    path = _gold_dir() / "entities.csv"
    out.to_csv(path, index=False, encoding="utf-8")
    results = cfg.path("results")
    results.mkdir(parents=True, exist_ok=True)
    (results / "gold_entities.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"wrote {path}")
    return 0


def _cmd_fetch_osm(kind: str, city: str, force: bool) -> int:
    """OSM places, roads+water or services for one city of configs/cities.yaml (D49)."""
    from crisislink.allocation.roads import fetch_roads, fetch_services, osm_file
    from crisislink.geocoding.gazetteer import fetch_osm, places_query

    cfg = get_config()
    bbox = cfg.city(city).bbox
    out = osm_file(cfg.path("data"), city, kind)
    if out.exists() and not force:
        print(f"{out} exists (use --force to download again)")
        return 0
    if kind == "places":
        fetch_osm(out, query=places_query(bbox))
    elif kind == "roads":
        fetch_roads(out, bbox)
    else:
        fetch_services(out, bbox)
    print(f"wrote {out} (OpenStreetMap data, ODbL)")
    return 0


def _cmd_simulate(scenario: str, seeds: list[int]) -> int:
    from crisislink.simulator.run import run

    cfg = get_config()
    report = run(cfg, cfg.path("results"), scenario=scenario, seeds=seeds)
    print(report["headline"])
    return 0


def _cmd_serve(
    scenario: str, policy: str, host: str, port: int, no_verify: bool, live: bool, city: str
) -> int:
    import uvicorn

    from crisislink.allocation.roads import osm_file
    from crisislink.api.app import Hub, build_session, create_app

    cfg = get_config()
    session = build_session(cfg, scenario, policy, verify=not no_verify, live=live, city=city)
    target = session
    if live:  # the dashboard can switch to any city whose map data is downloaded (D51)
        data = cfg.path("data")
        ready = {
            k: c.name
            for k, c in cfg.cities.items()
            if all(osm_file(data, k, kind).is_file() for kind in ("places", "roads", "services"))
        }

        def build(key: str):
            return build_session(cfg, scenario, policy, verify=not no_verify, live=True,
                                 city=key, pipe=session.pipeline)  # fmt: skip

        target = Hub({city: session}, city, builder=build, cities=ready)
        print(f"cities on the dashboard: {', '.join(ready.values())}", flush=True)
        token = cfg.env.telegram_bot_token
        if token:
            from crisislink.ingestion.telegram import TelegramBot

            TelegramBot(target, token).start()
            print("telegram bot: on", flush=True)
        else:
            print("telegram bot: off (no TELEGRAM_BOT_TOKEN in .env)", flush=True)
    else:
        print(
            f"replay mode: scenario {scenario!r}, press Step/Play on the dashboard; "
            "Telegram is off (add --live for live messages)",
            flush=True,
        )
    print(f"city: {session.city.name}", flush=True)  # live: the dashboard can switch it
    print(f"dashboard: http://{host}:{port}", flush=True)
    uvicorn.run(create_app(target), host=host, port=port, log_level="warning")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="crisislink")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="show configuration summary")
    sub.add_parser("check-models", help="verify models and write models/manifest.json")
    fetch = sub.add_parser("fetch-data", help="download public datasets into data/raw/")
    fetch.add_argument("names", nargs="*", help="dataset keys (default: all)")
    fetch.add_argument("--force", action="store_true", help="download even if present")
    sub.add_parser("prepare-data", help="build data/processed/public.parquet")
    packs = sub.add_parser("make-writer-packs", help="one gold-set sheet per writer")
    packs.add_argument("--writers", nargs="+", required=True, help="writer ids, e.g. W1 W2 W3")
    packs.add_argument("--seed", type=int, default=None, help="default: seed in config")
    sub.add_parser("collect-gold", help="merge returned sheets into gold_messages.csv")
    sub.add_parser("prepare-multilingual", help="languages + real non-English test set")
    checks = sub.add_parser("make-check-sheets", help="blind label-check sheets")
    checks.add_argument("--checkers", nargs="+", required=True, help="checker ids, e.g. C1 C2")
    checks.add_argument("--seed", type=int, default=None, help="default: seed in config")
    sub.add_parser("check-agreement", help="final gold labels and Cohen's kappa")
    sub.add_parser("gold-labels-from-cards", help="gold labels from cards, marked unverified")
    sub.add_parser("single-check", help="compare the one-person check with card labels")
    sub.add_parser("premark-entities", help="rule entity marks for the gold messages")
    sub.add_parser("entities-from-check", help="apply the entity check -> entities.csv")
    for name, what in (
        ("fetch-gazetteer", "OSM place names"),
        ("fetch-roads", "OSM roads and water"),
        ("fetch-services", "OSM fire stations and hospitals"),
    ):
        p = sub.add_parser(name, help=f"download {what} for a city (Overpass)")
        p.add_argument("--city", default="bengaluru", help="key in configs/cities.yaml")
        p.add_argument("--force", action="store_true", help="download even if present")
    sim = sub.add_parser("simulate", help="run the policies and ablations on a scenario")
    sim.add_argument("--scenario", default="bengaluru_acceptance")
    sim.add_argument("--seeds", type=int, nargs="+", default=[7, 8, 9])
    srv = sub.add_parser("serve", help="API + dashboard on a replayed scenario")
    srv.add_argument("--scenario", default="bengaluru_small")
    srv.add_argument(
        "--policy", default="optimised", choices=["fcfs", "priority", "optimised", "static"]
    )
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)
    srv.add_argument("--no-verify", action="store_true", help="dispatch without verification")
    srv.add_argument("--live", action="store_true", help="live intake (API box, Telegram)")
    srv.add_argument("--city", default="bengaluru", help="key in configs/cities.yaml (live)")
    args = parser.parse_args(argv)

    setup_logging_from_config()
    if args.command == "info":
        return _cmd_info()
    if args.command == "fetch-data":
        return _cmd_fetch_data(args.names, args.force)
    if args.command == "prepare-data":
        return _cmd_prepare_data()
    if args.command == "make-writer-packs":
        return _cmd_make_writer_packs(args.writers, args.seed)
    if args.command == "collect-gold":
        return _cmd_collect_gold()
    if args.command == "prepare-multilingual":
        return _cmd_prepare_multilingual()
    if args.command == "make-check-sheets":
        return _cmd_make_check_sheets(args.checkers, args.seed)
    if args.command == "check-agreement":
        return _cmd_check_agreement()
    if args.command == "gold-labels-from-cards":
        return _cmd_gold_labels_from_cards()
    if args.command == "single-check":
        return _cmd_single_check()
    if args.command == "premark-entities":
        return _cmd_premark_entities()
    if args.command == "entities-from-check":
        return _cmd_entities_from_check()
    kinds = {"fetch-gazetteer": "places", "fetch-roads": "roads", "fetch-services": "services"}
    if args.command in kinds:
        return _cmd_fetch_osm(kinds[args.command], args.city, args.force)
    if args.command == "simulate":
        return _cmd_simulate(args.scenario, args.seeds)
    if args.command == "serve":
        return _cmd_serve(
            args.scenario, args.policy, args.host, args.port, args.no_verify, args.live, args.city
        )
    return _cmd_check_models()


if __name__ == "__main__":
    raise SystemExit(main())
