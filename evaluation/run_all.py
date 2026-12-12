"""Single entry point that regenerates every table and figure in evaluation/results/.

Usage (from the project root, venv active):
    python evaluation/run_all.py            # run every registered step
    python evaluation/run_all.py --list     # list steps
    python evaluation/run_all.py --only baselines geocoding

Each phase registers its evaluation step in STEPS. A step receives the loaded config
and the results folder, and writes CSV/PNG files there. All randomness is seeded from
configs/default.yaml, so re-running reproduces the same numbers.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from crisislink.common.config import Config, load_config
from crisislink.common.logging_setup import get_logger, setup_logging
from crisislink.common.seed import set_seed
from crisislink.data import stats as dataset_stats
from crisislink.dedup import evaluate as dedup
from crisislink.geocoding import evaluate as geocoding
from crisislink.nlp import baselines, encoder_heads
from crisislink.simulator import run as simulation

log = get_logger("evaluation")

Step = Callable[[Config, Path], None]

# name -> step function, one or more per phase.
STEPS: dict[str, Step] = {
    "dataset_stats": dataset_stats.run,  # Phase 1
    "baselines": lambda cfg, results: baselines.run(cfg, results),  # Phase 2
    "encoder_heads": lambda cfg, results: encoder_heads.run(cfg, results),  # Phase 3
    "synthetic_training": lambda cfg, results: encoder_heads.run_synthetic(cfg, results),  # D52
    "geocoding": lambda cfg, results: geocoding.run(cfg, results),  # Phase 4
    "dedup": lambda cfg, results: dedup.run(cfg, results),  # Phase 4
    "simulation": lambda cfg, results: simulation.run(cfg, results),  # Phases 7 and 9
    "priority_sensitivity": lambda cfg, results: simulation.sensitivity(cfg, results),  # Phase 9
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="list steps and exit")
    parser.add_argument("--only", nargs="+", metavar="STEP", help="run only these steps")
    args = parser.parse_args(argv)

    if args.list:
        print("\n".join(STEPS) if STEPS else "(no evaluation steps registered yet)")
        return 0

    cfg = load_config()
    setup_logging(level=cfg.app.logging.level)
    results = cfg.path("results")
    results.mkdir(parents=True, exist_ok=True)

    selected = args.only or list(STEPS)
    unknown = [s for s in selected if s not in STEPS]
    if unknown:
        parser.error(f"unknown steps: {unknown}; available: {list(STEPS)}")
    for name in selected:
        set_seed(cfg.app.seed)  # each step starts from the same seed
        log.info("running step %s", name)
        STEPS[name](cfg, results)
    log.info("done: %d step(s), results in %s", len(selected), results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
