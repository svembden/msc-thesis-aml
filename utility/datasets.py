# utility/datasets.py
"""Dataset registry for the two benchmark datasets.

Every pipeline entrypoint takes a `--data {hi_small,elliptic}` flag
(default `hi_small`, so all pre-existing commands behave identically) and
threads the chosen name through to:

    - the per-dataset parquet/artifact paths under `data/out/<dataset>/`
    - the `dataset` column of the shared DB tables
      (label_corruption, method_runs, method_predictions, correlation, stats)

Only *plumbing* is dataset-aware. Method/algorithm code never sees the
dataset name — it consumes a `SplitData` and noisy labels, as always.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

HI_SMALL = "hi_small"
ELLIPTIC = "elliptic"
VALID_DATASETS = (HI_SMALL, ELLIPTIC)
DEFAULT_DATASET = HI_SMALL

# Categorical feature columns per dataset. Elliptic++ features are fully
# continuous/anonymized — the empty tuple makes SMOTENC/RSMOTE-NC degenerate
# to their pure-Euclidean paths (both detect categoricals from dtypes).
CATEGORICAL_COLUMNS = {
    HI_SMALL: (
        "payment_currency",
        "receiving_currency",
        "payment_format",
        "transaction_time_of_day",
    ),
    ELLIPTIC: (),
}


def validate(dataset: str) -> str:
    if dataset not in VALID_DATASETS:
        raise ValueError(f"unknown dataset '{dataset}'; valid: {VALID_DATASETS}")
    return dataset


def out_root(dataset: str) -> Path:
    """`data/out/<dataset>/`"""
    return PROJECT_ROOT / "data" / "out" / validate(dataset)


def methods_data_dir(dataset: str) -> Path:
    """`data/out/<dataset>/methods/_data` (the parquet split cache)."""
    return out_root(dataset) / "methods" / "_data"


def methods_output_root(dataset: str) -> Path:
    """`data/out/<dataset>/methods` (per-method artifact trees)."""
    return out_root(dataset) / "methods"


def split_paths(dataset: str) -> dict[str, Path]:
    d = methods_data_dir(dataset)
    return {
        "train": d / "train.parquet",
        "val": d / "val.parquet",
        "test": d / "test.parquet",
        "metadata": d / "preprocess_metadata.json",
        "raw_cache": d / "_raw_loaded.parquet",
    }


def add_data_argument(parser) -> None:
    """Attach the standard `--data` CLI flag to an argparse parser."""
    parser.add_argument(
        "--data",
        choices=list(VALID_DATASETS),
        default=DEFAULT_DATASET,
        help=f"Which benchmark dataset to run against (default: {DEFAULT_DATASET}).",
    )


# Boosting-round budget for the sensitivity / discrepancy harnesses on Elliptic.
# Elliptic is ~100x smaller than hi_small and converges in a few hundred rounds,
# so the large hi_small harness budgets are wasteful → cap at 400 (calibration,
# fixed-budget cells, etc.). The sens_analysis_xgb harness is the deliberate
# exception (it keeps early stopping + a high max), so it does NOT use this.
ELLIPTIC_SENSITIVITY_ROUNDS = 400


def sensitivity_num_boost_round(dataset: str, explicit, hi_small_default: int) -> int:
    """Resolve a sensitivity harness's boosting budget.

    An explicit CLI value always wins; otherwise elliptic → 400, hi_small →
    the harness's own default. Pass `--num-boost-round` to override.
    """
    if explicit is not None:
        return int(explicit)
    return ELLIPTIC_SENSITIVITY_ROUNDS if dataset == ELLIPTIC else hi_small_default
