# utility/backfill_model_opt.py
"""TEMPORARY — backfill `model_opt.json` + optimal-iteration metadata for
scenarios that were trained before the orchestrator added that step.

For each `<METHODS_OUTPUT_ROOT>/<method>/<scenario>/` directory:
    1. Read `training_history.csv` to find the val-AUCPR-maximising iter.
    2. Load `model.json`, slice it down to `best_iter + 1` trees, save
       the slice as `model_opt.json`.
    3. Patch `training_metadata.json` with an `optimal_iteration` block
       that matches what the live orchestrator now writes.

Selection rule is the same as the orchestrator's (`common.compute_optimal_iteration`)
— pure argmax of val AUCPR. We train to a fixed budget regardless, so
there is no early-stopping patience to enforce; we just pick the best
round post-hoc from the recorded trajectory. `rounds_since_best` is
recorded as a raw diagnostic.

Idempotent — re-running overwrites in place. Delete the file once every
existing scenario has been backfilled.

Usage:
    python -m utility.backfill_model_opt
    python -m utility.backfill_model_opt --method smotenc
    python -m utility.backfill_model_opt --dry-run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import xgboost as xgb

from main.methods import common
from utility.logger import get_logger

logger = get_logger(__name__)


METHODS = ("xgb", "xgb_spw", "smotenc", "smotenc_hybrid")


def _evals_result_from_history(history_csv: Path) -> dict:
    """Reconstruct the `evals_result` dict shape from `training_history.csv`.

    `save_training_history` writes one CSV column per `<split>_<metric>`
    plus a leading `iteration` column. We invert that: split on the
    first underscore to recover (split, metric) and re-build the nested
    dict that `compute_optimal_iteration` consumes.
    """
    df = pd.read_csv(history_csv)
    evals: dict[str, dict[str, list]] = {}
    for col in df.columns:
        if col == "iteration":
            continue
        split, _, metric = col.partition("_")
        if not metric:
            continue
        evals.setdefault(split, {})[metric] = df[col].tolist()
    return evals


def _iter_scenario_dirs(methods: Iterable[str]) -> Iterable[Path]:
    for method in methods:
        method_root = common.METHODS_OUTPUT_ROOT / method
        if not method_root.exists():
            logger.warning("Method dir not found, skipping: %s", method_root)
            continue
        for scenario_dir in sorted(p for p in method_root.iterdir() if p.is_dir()):
            yield scenario_dir


def _backfill_one(scenario_dir: Path, *, dry_run: bool = False) -> bool:
    model_path = scenario_dir / "model.json"
    history_path = scenario_dir / "training_history.csv"
    metadata_path = scenario_dir / "training_metadata.json"
    for required in (model_path, history_path, metadata_path):
        if not required.exists():
            logger.warning("[%s] missing %s — skipping.",
                           scenario_dir.name, required.name)
            return False

    evals_result = _evals_result_from_history(history_path)
    opt_info = common.compute_optimal_iteration(
        evals_result, metric="aucpr", maximize=True, split="val",
    )
    opt_n_trees = opt_info["n_trees"]

    full_booster = xgb.Booster()
    full_booster.load_model(str(model_path))
    n_rounds = opt_info["n_rounds_trained"]

    if opt_n_trees < n_rounds:
        opt_booster = full_booster[0:opt_n_trees]
        action = "sliced"
    else:
        opt_booster = full_booster
        action = "mirrored (final-round best)"

    opt_model_path = scenario_dir / "model_opt.json"
    if not dry_run:
        opt_booster.save_model(str(opt_model_path))

        with metadata_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["optimal_iteration"] = opt_info
        with metadata_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=str)

    logger.info(
        "[%s] opt iter=%d (val AUCPR=%.4f, %d rounds before end) — %s "
        "model_opt.json + metadata%s.",
        scenario_dir.relative_to(common.METHODS_OUTPUT_ROOT),
        opt_info["iteration"], opt_info["best_score"],
        opt_info["rounds_since_best"], action,
        " (dry-run, nothing written)" if dry_run else "",
    )
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--method", choices=METHODS,
        help="Restrict to one method. Default: all of {xgb, xgb_spw, smotenc}.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Compute everything but don't write model_opt.json or update metadata.",
    )
    args = parser.parse_args()

    methods = (args.method,) if args.method else METHODS
    n_processed = 0
    n_skipped = 0
    for scenario_dir in _iter_scenario_dirs(methods):
        if _backfill_one(scenario_dir, dry_run=args.dry_run):
            n_processed += 1
        else:
            n_skipped += 1

    logger.info(
        "Backfill %s: processed=%d  skipped=%d.",
        "dry-run" if args.dry_run else "complete",
        n_processed, n_skipped,
    )


if __name__ == "__main__":
    main()
