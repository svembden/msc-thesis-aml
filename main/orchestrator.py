# main/orchestrator.py
"""
Top-level entrypoint for the noise-robustness benchmark.

Pick a method (`--method xgb` / `xgb_spw`), and the orchestrator:
    1. Ensures the parquet splits exist (runs `main.methods.preprocess` if not).
    2. Ensures the DB tables exist.
    3. Loads splits once into memory.
    4. Walks the scenario list (baseline + every (noise_method, level) in
       `label_corruption`), training one model per scenario, persisting it
       (model + importance + metadata to disk, predictions + summary to DB).
    5. Skips scenarios that already have a `method_runs` row (resume).

CLI:
    python -m main.orchestrator --method xgb
    python -m main.orchestrator --method xgb_spw
    python -m main.orchestrator --method smotenc --only NCAR:0.20,NCAR:0.30
    NOTE (RAN): python -m main.orchestrator --method smotenc_hybrid
    python -m main.orchestrator --method cl
    NOTE (RAN): python -m main.orchestrator --method cl_spw
    NOTE (RAN): python -m main.orchestrator --method rsmote
    NOTE (RAN): python -m main.orchestrator --method rsmote_hybrid 
    NOTE python -m main.orchestrator --method cnlcu           # CNLCU-S (soft truncation)
    NOTE python -m main.orchestrator --method cnlcu_hard      # CNLCU-H (hard truncation)
    NOTE python -m main.orchestrator --method codis           # CoDis (faithful, raw L_J)
    NOTE python -m main.orchestrator --method codis_norm      # CoDis-norm (per-round standardised L_J)
    python -m main.orchestrator --method curvenet        # CurveNet (probe loss-curve + TPE-searched weights)
    NOTE python -m main.orchestrator --method ulc             # ULC (class-specific GMM + epistemic uncertainty, soft relabel)
    TODO: python -m main.orchestrator --method citl            # CitL (conformal per-round |P| weighting + pruning)
    NOTE python -m main.orchestrator --method citl_aml        # CitL-AML (Mondrian per-class q + observed-positive weight floor)
    NOTE python -m main.orchestrator --method cbs             # CBS (per-class selection + CSA + EMA/ACM, classical)
    NOTE python -m main.orchestrator --method cbs_aml         # CBS-AML (late-window ACM + budgeted hidden-positive promotion)
    NOTE python -m main.orchestrator --method cbs_citl        # CBS-CitL (conformal weighting + conformal-gated budgeted promotion)
    python -m main.orchestrator --all --data elliptic                  # run every registered method
    python -m main.orchestrator --method xgb --only NCAR:0.10
    python -m main.orchestrator --method xgb --rerun NAR1:0.50,NAR1:0.70
    python -m main.orchestrator --method xgb --rerun    # wipe + retrain all scenarios
    python -m main.orchestrator --method xgb --list
    
Sensitivity analysisc (TODO):
    rsmote sensitivity
    curvenet dirty val
    citl gamma
    citl dirty val
    cbs citl dirty val
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import psycopg

from main.methods import cbs as cbs_module
from main.methods import cbs_aml as cbs_aml_module
from main.methods import cbs_citl as cbs_citl_module
from main.methods import citl as citl_module
from main.methods import citl_aml as citl_aml_module
from main.methods import cl as cl_module
from main.methods import cl_spw as cl_spw_module
from main.methods import cnlcu as cnlcu_module
from main.methods import cnlcu_hard as cnlcu_hard_module
from main.methods import codis as codis_module
from main.methods import codis_norm as codis_norm_module
from main.methods import curvenet as curvenet_module
from main.methods import common, persistence, preprocess as methods_preprocess, scenarios as scn
from main.methods import rsmote as rsmote_module
from main.methods import rsmote_hybrid as rsmote_hybrid_module
from main.methods import smotenc as smotenc_module
from main.methods import smotenc_hybrid as smotenc_hybrid_module
from main.methods import ulc as ulc_module
from main.methods import xgb as xgb_module
from main.methods import xgb_spw as xgb_spw_module
from utility import DB_CONFIG, datasets
from utility.logger import get_logger

logger = get_logger(__name__)


# =========================================================
# METHOD REGISTRY
# =========================================================

METHOD_REGISTRY = {
    xgb_module.NAME:            xgb_module,
    xgb_spw_module.NAME:        xgb_spw_module,
    smotenc_module.NAME:        smotenc_module,
    smotenc_hybrid_module.NAME: smotenc_hybrid_module,
    rsmote_module.NAME:         rsmote_module,
    rsmote_hybrid_module.NAME:  rsmote_hybrid_module,
    cl_module.NAME:             cl_module,
    cl_spw_module.NAME:         cl_spw_module,
    cnlcu_module.NAME:          cnlcu_module,
    cnlcu_hard_module.NAME:     cnlcu_hard_module,
    codis_module.NAME:          codis_module,
    codis_norm_module.NAME:     codis_norm_module,
    curvenet_module.NAME:       curvenet_module,
    ulc_module.NAME:            ulc_module,
    citl_module.NAME:           citl_module,
    citl_aml_module.NAME:       citl_aml_module,
    cbs_module.NAME:            cbs_module,
    cbs_aml_module.NAME:        cbs_aml_module,
    cbs_citl_module.NAME:       cbs_citl_module,
}

# Base method → hybrid variant, for the `--hybrid` convenience flag.
HYBRID_MAP = {
    smotenc_module.NAME: smotenc_hybrid_module.NAME,
    rsmote_module.NAME:  rsmote_hybrid_module.NAME,
}

# Sentinel `rerun_tokens` value meaning "bare --rerun was given, wipe every
# scenario for this method". Distinguishes "flag absent" (None) from "flag
# present with no value" (this constant) from "flag with a comma-list".
RERUN_ALL_SENTINEL = "__ALL__"


# =========================================================
# SCENARIO RUNNER
# =========================================================

def _run_one_scenario(
    method_name: str,
    method_module,
    scenario: scn.Scenario,
    splits: common.SplitData,
    conn,
    dataset: str = datasets.DEFAULT_DATASET,
):
    """Train one (method, scenario) end-to-end, persist artifacts + DB rows."""
    label = scenario.label
    logger.info("=" * 60)
    logger.info("[%s | %s | %s] scenario start", method_name, label, dataset)
    logger.info("=" * 60)

    # 1) Build noisy training labels (no-op for the NONE baseline).
    y_train_noisy = common.apply_corruption(
        splits.y_train, splits.tid_train, conn,
        scenario.noise_method, scenario.noise_level,
        dataset=dataset,
    )

    # 2) Train + evaluate. Per the method contract, run_xgb_method
    #    returns a TrainResult with predictions for all three splits.
    result = method_module.train(splits, y_train_noisy, logger=logger)

    # 3) On-disk artifacts.
    artifact_dir = common.scenario_dir(
        method_name, scenario.noise_method, scenario.noise_level, dataset=dataset,
    )
    artifact_dir.mkdir(parents=True, exist_ok=True)
    common.save_model(result.booster, artifact_dir / "model.json")
    common.save_feature_importance(result.booster, artifact_dir / "feature_importance.csv")
    common.save_training_history(result.evals_result, artifact_dir / "training_history.csv")

    # 3b) Optimal-iteration model. We always train to the full budget so
    #     model.json is independent of val labels, but we also slice the
    #     booster at the val-AUCPR-maximising iteration and persist it
    #     as model_opt.json. Selection is pure argmax — there is no
    #     patience because we never actually stop training; we just pick
    #     the best round post-hoc from the trajectory. When the best
    #     iteration is the final round, the sliced booster equals the
    #     full booster and model_opt.json mirrors model.json.
    opt_info = common.compute_optimal_iteration(
        result.evals_result, metric="aucpr", maximize=True, split="val",
    )
    opt_n_trees = opt_info["n_trees"]
    if opt_n_trees < result.num_boost_round:
        opt_booster = result.booster[0:opt_n_trees]
        logger.info(
            "[%s | %s] optimal iter=%d (val AUCPR=%.4f, %d rounds before end) "
            "— saving sliced model_opt.json.",
            method_name, label, opt_info["iteration"], opt_info["best_score"],
            opt_info["rounds_since_best"],
        )
    else:
        opt_booster = result.booster
        logger.info(
            "[%s | %s] optimal iter=%d (val AUCPR=%.4f) at final round — "
            "model_opt.json mirrors model.json.",
            method_name, label, opt_info["iteration"], opt_info["best_score"],
        )
    common.save_model(opt_booster, artifact_dir / "model_opt.json")

    metadata_payload = {
        "method": method_name,
        "dataset": dataset,
        "scenario": {
            "noise_method": scenario.noise_method,
            "noise_level": scenario.noise_level,
            "label": label,
        },
        "params": result.params_effective,
        "num_boost_round": result.num_boost_round,
        "scale_pos_weight": result.scale_pos_weight,
        "train_pos_rate_noisy": result.train_pos_rate_noisy,
        "split_sizes": {
            "train": int(len(splits.tid_train)),
            "val":   int(len(splits.tid_val)),
            "test":  int(len(splits.tid_test)),
        },
        "metrics": {
            "train": result.train_metrics,
            "val":   result.val_metrics,
            "test":  result.test_metrics,
        },
        "test_threshold_report": result.test_threshold_report,
        # Per-round history (used for diagnostics, not for stopping).
        "evals_history": {
            "train_aucpr_last": result.evals_result.get("train", {}).get("aucpr", [None])[-1],
            "val_aucpr_last":   result.evals_result.get("val", {}).get("aucpr", [None])[-1],
            # Methods that watch val only (codis, cbs, and curvenet's weighted
            # fallback) record no train history — count val rounds instead so
            # this stays the number of rounds actually logged, not 0.
            "rounds_recorded":  len(result.evals_result.get("train", {}).get("aucpr", [])
                                    or result.evals_result.get("val", {}).get("aucpr", [])),
        },
        # Post-hoc val-AUCPR-maximiser. `metrics_at_opt` records train/val
        # metric values at that iter so downstream analysis can compare
        # "fixed budget" vs "opt" without reloading the per-round CSV.
        "optimal_iteration": opt_info,
    }
    common.save_training_metadata(metadata_payload, artifact_dir / "training_metadata.json")

    # 4) DB commit (atomic predictions + run summary).
    persistence.commit(conn, method_name, scenario, splits, result, artifact_dir,
                       dataset=dataset)

    logger.info("[%s | %s] DONE — test AUCPR=%.4f  AUC=%.4f  log_loss=%.4f",
                method_name, label,
                result.test_metrics["aucpr"],
                result.test_metrics["auc"],
                result.test_metrics["log_loss"])


# =========================================================
# MAIN
# =========================================================

def run(
    method_name: str,
    only_tokens: str | None = None,
    rerun_tokens: str | None = None,
    list_only: bool = False,
    force_preprocess: bool = False,
    dataset: str = datasets.DEFAULT_DATASET,
):
    if method_name not in METHOD_REGISTRY:
        raise SystemExit(
            f"unknown --method '{method_name}'. Valid: {sorted(METHOD_REGISTRY)}"
        )
    dataset = datasets.validate(dataset)
    method_module = METHOD_REGISTRY[method_name]

    # Per-dataset fixed boosting budget (2500 hi_small / 800 elliptic). Every
    # method resolves its `num_boost_round=None` default against this.
    common.set_active_num_boost_round(dataset)

    pipeline_start = time.perf_counter()
    logger.info("#" * 60)
    logger.info("# METHOD `%s` ORCHESTRATOR START (dataset=%s)", method_name, dataset)
    logger.info("#" * 60)

    # DB connect once, reuse for the whole run (transactions are scoped per scenario).
    with psycopg.connect(**DB_CONFIG) as conn:
        persistence.ensure_tables(conn)

        scenarios = scn.build_scenarios(conn, dataset=dataset)

        if list_only:
            persistence.list_scenarios(conn, method_name, scenarios, dataset=dataset)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT noise_method, noise_level
                    FROM method_runs
                    WHERE dataset = %s AND method = %s
                    """,
                    (dataset, method_name),
                )
                done_keys = {(m, float(lvl)) for m, lvl in cur.fetchall()}
            pending = [
                s.label for s in scenarios
                if (s.noise_method, float(s.noise_level)) not in done_keys
            ]
            logger.info(
                "[%s | %s] PENDING %d/%d scenarios.",
                method_name, dataset, len(pending), len(scenarios),
            )
            if pending:
                logger.info("[%s | %s] Pending scenarios: %s",
                            method_name, dataset, ", ".join(pending))
            logger.info("--list given; exiting.")
            return

    # Parquet splits are only needed for training (never for --list).
    paths = datasets.split_paths(dataset)
    parquets_missing = not all(
        paths[k].exists() for k in ("train", "val", "test")
    )
    if force_preprocess or parquets_missing:
        logger.info(
            "Running noise-aware preprocess (missing=%s, force=%s).",
            parquets_missing, force_preprocess,
        )
        methods_preprocess.run_preprocess(force=force_preprocess, dataset=dataset)

    # Re-open DB after preprocessing for the actual train/resume loop.
    with psycopg.connect(**DB_CONFIG) as conn:
        persistence.ensure_tables(conn)

        scenarios = scn.build_scenarios(conn, dataset=dataset)

        # --rerun: drop rows for the named scenarios so they become PENDING.
        # A bare `--rerun` (no value) means "every scenario for this method".
        if rerun_tokens == RERUN_ALL_SENTINEL:
            logger.info("--rerun given without scenarios: wiping all %d scenarios for method '%s'.",
                        len(scenarios), method_name)
            for sc in scenarios:
                persistence.delete_scenario(conn, method_name, sc.noise_method, sc.noise_level,
                                            dataset=dataset)
        else:
            rerun_scns = scn.parse_scenario_list(rerun_tokens)
            for sc in rerun_scns:
                persistence.delete_scenario(conn, method_name, sc.noise_method, sc.noise_level,
                                            dataset=dataset)

        # --only: filter the scenario list.
        only_scns = scn.parse_scenario_list(only_tokens)
        if only_scns:
            scenarios = scn.filter_scenarios(scenarios, only=only_scns)
            logger.info(
                "Restricted to %d scenarios via --only: %s",
                len(scenarios), ", ".join(s.label for s in scenarios),
            )

        # Splits load is expensive (~1.5 GB). Only do it if there's actual
        # work — saves time on --list / fully-done resume invocations.
        splits = None

        n_done = 0
        n_skipped = 0
        n_failed = 0
        for sc in scenarios:
            if persistence.is_scenario_done(conn, method_name, sc.noise_method, sc.noise_level,
                                            dataset=dataset):
                logger.info(
                    "[%s | %s] already done — skipping. Use --rerun %s to force.",
                    method_name, sc.label,
                    f"{sc.noise_method}:{sc.noise_level:.2f}" if not sc.is_baseline else "baseline",
                )
                n_skipped += 1
                continue

            if splits is None:
                splits = common.load_splits(dataset=dataset)

            try:
                _run_one_scenario(method_name, method_module, sc, splits, conn,
                                  dataset=dataset)
                n_done += 1
            except Exception as e:
                n_failed += 1
                logger.exception(
                    "[%s | %s] FAILED: %s. Continuing with next scenario.",
                    method_name, sc.label, e,
                )

    elapsed = time.perf_counter() - pipeline_start
    logger.info("#" * 60)
    logger.info(
        "# METHOD `%s` ORCHESTRATOR DONE in %.2fs (%.1f min)  "
        "trained=%d  skipped=%d  failed=%d",
        method_name, elapsed, elapsed / 60, n_done, n_skipped, n_failed,
    )
    logger.info("#" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Train one XGBoost-based method across every label-corruption scenario.",
    )
    method_group = parser.add_mutually_exclusive_group(required=True)
    method_group.add_argument(
        "--method",
        nargs="+",
        choices=sorted(METHOD_REGISTRY),
        metavar="METHOD",
        help="One or more methods to run in order (e.g. --method xgb xgb_spw).",
    )
    method_group.add_argument(
        "--all", action="store_true",
        help="Run every registered method sequentially.",
    )
    parser.add_argument(
        "--only",
        help="Comma-separated scenario tokens to run "
             "(e.g. 'baseline,NCAR:0.10,NAR1:0.50'). Skips all others.",
    )
    parser.add_argument(
        "--rerun",
        nargs="?",
        const=RERUN_ALL_SENTINEL,
        default=None,
        help="Comma-separated scenario tokens to delete (predictions + run row) "
             "before running. Forces re-training of those scenarios. "
             "If passed with no value, every scenario for this method is wiped "
             "and re-run.",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="Print scenario status (DONE / PENDING) for this method and exit.",
    )
    parser.add_argument(
        "--force-preprocess", action="store_true",
        help="Re-run main.methods.preprocess from the DB even if parquet cache exists.",
    )
    datasets.add_data_argument(parser)
    parser.add_argument(
        "--hybrid", action="store_true",
        help="Only valid with --method smotenc / rsmote: switches to the hybrid "
             "variant (sampling_strategy=0.1 + scale_pos_weight matched to residual "
             "imbalance). Persists under '<method>_hybrid' in DB / folder dirs. "
             "Equivalent to passing --method smotenc_hybrid / rsmote_hybrid.",
    )
    args = parser.parse_args()

    if args.all and args.list:
        logger.info("--all --list: listing every method and its pending scenarios (no training).")

    if args.hybrid:
        if args.all or not any(m in HYBRID_MAP for m in args.method):
            raise SystemExit(
                "--hybrid only applies to --method smotenc / rsmote (or a list that "
                "includes one). Use --method smotenc_hybrid / rsmote_hybrid directly "
                "when running --all.",
            )
        args.method = [HYBRID_MAP.get(m, m) for m in args.method]

    methods_to_run = sorted(METHOD_REGISTRY) if args.all else args.method
    for i, method_name in enumerate(methods_to_run):
        run(
            method_name=method_name,
            only_tokens=args.only,
            rerun_tokens=args.rerun,
            list_only=args.list,
            # When iterating across methods, preprocessing only needs to be
            # forced once — subsequent runs reuse the freshly written parquets.
            force_preprocess=args.force_preprocess and i == 0,
            dataset=args.data,
        )


if __name__ == "__main__":
    main()
