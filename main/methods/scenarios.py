# main/methods/scenarios.py
"""
Scenario list for the methods pipeline.

A "scenario" is a (noise_method, noise_level) pair. The list is the
NONE baseline followed by every distinct (noise_method, noise_level)
present in the `label_corruption` table. Using the DB as the source
of truth means new noise levels added later are automatically picked
up by every method run without touching this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import psycopg

from utility import DB_CONFIG, datasets
from utility.logger import get_logger

logger = get_logger(__name__)

LABEL_CORRUPTION_TABLE = "label_corruption"

# Sentinel used everywhere for the "no corruption" baseline. Stored as-is
# in `method_runs.noise_method`; orchestrator and persistence both
# special-case it so we don't hit `label_corruption` for it.
BASELINE_METHOD = "NONE"
BASELINE_LEVEL = 0.0


@dataclass(frozen=True)
class Scenario:
    noise_method: str
    noise_level: float

    @property
    def is_baseline(self) -> bool:
        return self.noise_method == BASELINE_METHOD and self.noise_level == BASELINE_LEVEL

    @property
    def label(self) -> str:
        if self.is_baseline:
            return "baseline"
        return f"{self.noise_method}_{self.noise_level:.2f}"


# =========================================================
# DB LISTING
# =========================================================

def _distinct_corruption_scenarios(conn, dataset: str) -> List[Scenario]:
    """Pull distinct (noise_method, noise_level) pairs from label_corruption.

    Ordered lexicographically so the noise families group together
    (NAR1 → NCAR → NNAR-NN → NNAR-P) and levels ascend within each family,
    which makes the log output easy to scan during long runs.
    """
    with conn.cursor() as cur:
        cur.execute(f"""
            SELECT noise_method, noise_level
            FROM {LABEL_CORRUPTION_TABLE}
            WHERE dataset = %s
            GROUP BY noise_method, noise_level
            ORDER BY noise_method, noise_level
        """, (dataset,))
        rows = cur.fetchall()
    return [Scenario(noise_method=str(m), noise_level=float(lvl)) for m, lvl in rows]


def build_scenarios(conn=None, dataset: str = datasets.DEFAULT_DATASET) -> List[Scenario]:
    """Baseline + every (method, level) present in label_corruption."""
    dataset = datasets.validate(dataset)
    own_conn = conn is None
    if own_conn:
        conn = psycopg.connect(**DB_CONFIG)
    try:
        corrupted = _distinct_corruption_scenarios(conn, dataset)
    finally:
        if own_conn:
            conn.close()

    scenarios = [Scenario(BASELINE_METHOD, BASELINE_LEVEL)] + corrupted
    logger.info(
        "Built %d scenarios for dataset `%s`: %s",
        len(scenarios), dataset, ", ".join(s.label for s in scenarios),
    )
    return scenarios


# =========================================================
# CLI PARSING HELPERS  (used by the orchestrator)
# =========================================================

def parse_scenario_token(token: str) -> Scenario:
    """Parse 'NCAR:0.10' / 'baseline' / 'NONE:0.0' into a Scenario.

    Raises ValueError on malformed input — the orchestrator wraps this
    in argparse so the user sees a clean error message.
    """
    token = token.strip()
    if not token:
        raise ValueError("empty scenario token")
    if token.lower() in ("baseline", "none", "none:0.0", "none:0"):
        return Scenario(BASELINE_METHOD, BASELINE_LEVEL)
    if ":" not in token:
        raise ValueError(
            f"scenario token '{token}' must be 'baseline' or 'METHOD:LEVEL' "
            "(e.g. 'NCAR:0.10')"
        )
    m, lvl = token.split(":", 1)
    try:
        return Scenario(noise_method=m.strip(), noise_level=float(lvl))
    except ValueError as e:
        raise ValueError(f"invalid level in scenario token '{token}': {e}")


def parse_scenario_list(tokens: Optional[str]) -> List[Scenario]:
    """Comma-separated scenario list. Empty / None → empty list."""
    if not tokens:
        return []
    return [parse_scenario_token(t) for t in tokens.split(",")]


def filter_scenarios(
    scenarios: List[Scenario],
    only: Optional[List[Scenario]] = None,
) -> List[Scenario]:
    """If `only` is provided, return scenarios in `scenarios` that match any in `only`.

    Matching is by (noise_method, noise_level) equality. Order follows
    the original scenario list (so output stays grouped by family).
    """
    if not only:
        return scenarios
    wanted = {(s.noise_method, s.noise_level) for s in only}
    result = [s for s in scenarios if (s.noise_method, s.noise_level) in wanted]
    missing = wanted - {(s.noise_method, s.noise_level) for s in result}
    if missing:
        logger.warning(
            "Requested scenarios not present in DB / scenario list: %s",
            sorted(missing),
        )
    return result
