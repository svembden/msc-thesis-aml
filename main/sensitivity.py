# main/sensitivity.py
"""Driver for ALL sensitivity / discrepancy harnesses on one dataset.

    python -m main.sensitivity --data elliptic
    python -m main.sensitivity --data elliptic --only citl_gamma,cnlcu_sensitivity
    python -m main.sensitivity --list
    python -m main.sensitivity --data hi_small --skip-compare

For each registered harness it runs `python -m main.<harness>.run --data <d>`
followed by the harness's tabulation step (`compare` — codis_discrepancy uses
`plots` instead), forwarding the `--data` flag. Sequential subprocesses keep
each harness's own resume logic intact (every run.py skips cells whose
result.json already exists), so this driver is interrupt-and-rerun safe for
free. A failing harness is logged and the driver continues; the exit code is
non-zero if anything failed.

Harness-specific knobs (e.g. --scenarios, --gammas) keep their per-harness
defaults — run the harness module directly to override them.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

from utility import datasets
from utility.logger import get_logger

logger = get_logger(__name__)

# (harness package, tabulation submodule) — run.py is implied first.
HARNESSES: list[tuple[str, str | None]] = [
    ("sens_analysis_xgb", "compare"),
    ("smote_gower_discrepancy", "compare"),
    ("rsmote_gower_discrepancy", "compare"),
    ("cnlcu_sensitivity", "compare"),
    ("codis_discrepancy", "plots"),
    ("curvenet_dirty_val", "compare"),
    ("citl_dirty_val", "compare"),
    ("citl_gamma", "compare"),
    ("cbs_citl_dirty_val", "compare"),
]


def _run_module(module: str, data: str, extra_args: list[str] | None = None) -> bool:
    cmd = [sys.executable, "-m", module, "--data", data, *(extra_args or [])]
    logger.info(">>> %s", " ".join(cmd))
    start = time.perf_counter()
    proc = subprocess.run(cmd)
    ok = proc.returncode == 0
    logger.info("<<< %s %s in %.1f min", module,
                "OK" if ok else f"FAILED (exit {proc.returncode})",
                (time.perf_counter() - start) / 60)
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run every sensitivity/discrepancy harness for one dataset.")
    datasets.add_data_argument(parser)
    parser.add_argument(
        "--only",
        help="Comma-separated harness names to run (default: all). "
             f"Valid: {', '.join(h for h, _ in HARNESSES)}",
    )
    parser.add_argument(
        "--skip-compare", action="store_true",
        help="Run only the run.py stages, skip the compare/plots tabulation.",
    )
    parser.add_argument(
        "--rerun", action="store_true",
        help="Force every harness to recompute all cells, ignoring existing "
             "result.json files (forwards --rerun to each run.py).",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="Print the registered harnesses and exit.",
    )
    args = parser.parse_args()

    if args.list:
        for h, tab in HARNESSES:
            logger.info("  %-28s (tabulate: %s)", h, tab or "-")
        return

    selected = [h.strip() for h in args.only.split(",")] if args.only else [h for h, _ in HARNESSES]
    registry = dict(HARNESSES)
    unknown = [h for h in selected if h not in registry]
    if unknown:
        raise SystemExit(f"unknown harness(es) {unknown}; valid: {sorted(registry)}")

    pipeline_start = time.perf_counter()
    logger.info("#" * 64)
    logger.info("# SENSITIVITY DRIVER START (dataset=%s, harnesses=%s)",
                args.data, ", ".join(selected))
    logger.info("#" * 64)

    failures: list[str] = []
    run_args = ["--rerun"] if args.rerun else []
    for h in selected:
        if not _run_module(f"main.{h}.run", args.data, run_args):
            failures.append(f"main.{h}.run")
            continue  # skip tabulation of a failed harness
        tab = registry[h]
        if tab and not args.skip_compare:
            if not _run_module(f"main.{h}.{tab}", args.data):
                failures.append(f"main.{h}.{tab}")

    elapsed = (time.perf_counter() - pipeline_start) / 60
    logger.info("#" * 64)
    if failures:
        logger.error("# SENSITIVITY DRIVER DONE in %.1f min — %d FAILURE(S): %s",
                     elapsed, len(failures), ", ".join(failures))
        raise SystemExit(1)
    logger.info("# SENSITIVITY DRIVER DONE in %.1f min — all harnesses OK.", elapsed)


if __name__ == "__main__":
    main()
