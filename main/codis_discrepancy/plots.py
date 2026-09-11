# main/codis_discrepancy/plots.py
"""
Plots + compare/verdict for the CoDis discrepancy diagnostic.

Reads the artifacts written by `main.codis_discrepancy.run` for each scenario and does two
things (mirroring the run+`compare` split used by the other sensitivity harnesses, but bundled
into one entrypoint because both consume the same `per_round_metrics.csv`):

1. COMPARE — distils each scenario's per-round metrics into a one-line summary, writes
   `<config>/compare_summary.csv`, and logs a per-scenario table + an overall VERDICT on the
   two questions the diagnostic exists to answer:
     * MAGNITUDE  — is L_D so small (L_D << the BCE loss scale of L_C) that the raw CoDis
                    joint loss L_J = L_C - alpha*L_D degenerates to two-booster co-teaching
                    small-loss selection? (=> motivates the z-standardised `codis_norm`.)
     * DETECTOR   — does L_D still rank the known injected flips (peak AUROC across rounds),
                    i.e. is the signal strong-but-tiny rather than absent?

2. PLOTS — under `<out_dir>/plots/`:
     * round_vs_LD.png            — mean L_D (all / flipped / clean) + clean val floor vs round.
     * LD_hist_flipped_vs_clean.png — per-sample L_D at the most informative persisted round.
     * auroc_vs_round.png         — L_D-as-flip-detector AUROC (global + within obs-negative).

CLI:
    python -m main.codis_discrepancy.plots [--scenarios NAR1:0.70,NNAR-NN:0.30] [--config default]
"""

from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from main.codis_discrepancy import run as codis_run
from main.codis_discrepancy.run import DEFAULT_SCENARIOS
from utility import datasets
from main.methods import scenarios as scn
from utility.logger import get_logger

logger = get_logger(__name__)

_EPS = 1e-6  # floor for log-scale L_D display

# Verdict thresholds (see module docstring).
STRONG_AUROC = 0.90        # peak flip-detector AUROC at/above this => "strong" detector
INFORMATIVE_AUROC = 0.70   # ... above this but below STRONG => "informative"
# Peak mean L_D below this is orders under the BCE loss scale of L_C (per-sample logloss
# ~ 1e-2..1e-1), so the raw L_J = L_C - alpha*L_D is dominated by L_C => co-teaching.
LD_NEGLIGIBLE = 1e-3


def _persisted_rounds(sample_df: pd.DataFrame) -> list[int]:
    rounds = []
    for c in sample_df.columns:
        if c.startswith("LD_round_"):
            rounds.append(int(c.removeprefix("LD_round_")))
    return sorted(rounds)


def _plot_round_vs_ld(metrics: pd.DataFrame, out_path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    r = metrics["round"].to_numpy()
    ax.plot(r, metrics["mean_LD_all"], "-o", label="all rows", color="#333333")
    ax.plot(r, metrics["mean_LD_flipped"], "-s", label="flipped", color="#d1495b")
    ax.plot(r, metrics["mean_LD_clean"], "-^", label="clean", color="#2e86ab")
    ax.plot(r, metrics["mean_LD_val_floor"], "--", label="val floor (clean data)",
            color="#999999")
    ax.set_xscale("log")
    ax.set_xlabel("boosting round")
    ax.set_ylabel(r"mean per-sample $\mathcal{L}_D$ (JS divergence, bits)")
    ax.set_title("Inter-model discrepancy across boosting rounds")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_auroc_vs_round(metrics: pd.DataFrame, out_path):
    # Baseline (no injected flips) has no positives to detect: every AUROC is NaN,
    # which leaves the log x-axis with no finite points and crashes tight_layout.
    if not np.isfinite(metrics["auroc_flip_global"].to_numpy(dtype=np.float64)).any():
        logger.info("No injected flips (AUROC undefined) — skipping %s.", out_path.name)
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    r = metrics["round"].to_numpy()
    ax.plot(r, metrics["auroc_flip_global"], "-o", label="global", color="#333333")
    ax.plot(r, metrics["auroc_flip_within_obsneg"], "-s",
            label="within observed-negative (hidden positives)", color="#d1495b")
    ax.axhline(0.5, ls=":", color="#999999", label="chance (0.5)")
    ax.set_xscale("log")
    ax.set_xlabel("boosting round")
    ax.set_ylabel(r"AUROC of $\mathcal{L}_D$ as flip detector")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Is the discrepancy informative about injected flips?")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_ld_hist(sample_df: pd.DataFrame, metrics: pd.DataFrame, out_path):
    persisted = _persisted_rounds(sample_df)
    if not persisted:
        logger.warning("No persisted per-sample rounds; skipping histogram.")
        return
    # Pick the most informative persisted round by global AUROC.
    auroc_by_round = dict(zip(metrics["round"], metrics["auroc_flip_global"]))
    best_round = max(persisted, key=lambda rr: (auroc_by_round.get(rr, np.nan)
                                                if np.isfinite(auroc_by_round.get(rr, np.nan))
                                                else -1))
    col = f"LD_round_{best_round}"
    ld = sample_df[col].to_numpy(dtype=np.float64)
    flipped = sample_df["flipped"].to_numpy().astype(bool)
    if not flipped.any():
        logger.info("No injected flips — skipping %s.", out_path.name)
        return

    ld_log = np.log10(np.clip(ld, _EPS, None))
    bins = np.linspace(ld_log.min(), ld_log.max(), 60)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(ld_log[~flipped], bins=bins, density=True, alpha=0.55,
            label=f"clean (n={int((~flipped).sum())})", color="#2e86ab")
    ax.hist(ld_log[flipped], bins=bins, density=True, alpha=0.55,
            label=f"flipped (n={int(flipped.sum())})", color="#d1495b")
    ax.set_xlabel(r"$\log_{10}\,\mathcal{L}_D$ (per-sample JS divergence)")
    ax.set_ylabel("density")
    ax.set_title(f"Per-sample discrepancy at round {best_round} (clean floor {_EPS:g})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# =========================================================
# COMPARE / VERDICT
# =========================================================

def _fmt(v, spec="%.3f"):
    return "NA" if v is None or (isinstance(v, float) and not np.isfinite(v)) else (spec % v)


def _scenario_summary(metrics: pd.DataFrame, label: str) -> dict:
    """Distil one scenario's per-round metrics into a single verdict row.

    `peak_LD` is the max mean L_D over the round window (the best case for the signal — if even
    the peak is tiny the magnitude point is made); the detector / separation metrics are read at
    the round where the global flip-AUROC peaks (the most informative round).
    """
    m = metrics
    rounds = m["round"].to_numpy()
    has_flips = bool(np.isfinite(m["auroc_flip_global"].to_numpy(dtype=np.float64)).any())

    # Magnitude: peak mean L_D over rounds (flipped rows if we have them, else all rows).
    ld_col = "mean_LD_flipped" if has_flips else "mean_LD_all"
    ld = m[ld_col].to_numpy(dtype=np.float64)
    i_ld = int(np.nanargmax(ld))
    peak_ld = float(ld[i_ld])

    val_aucpr = m["mean_model_aucpr_val"].to_numpy(dtype=np.float64)
    s = {
        "scenario": label,
        "has_flips": has_flips,
        "peak_LD": peak_ld,
        "peak_LD_round": int(rounds[i_ld]),
        "val_floor_at_peak_LD": float(m["mean_LD_val_floor"].to_numpy(dtype=np.float64)[i_ld]),
        "model_aucpr_val_max": float(np.nanmax(val_aucpr)) if np.isfinite(val_aucpr).any() else float("nan"),
        "magnitude_verdict": "negligible" if peak_ld < LD_NEGLIGIBLE else "non-negligible",
    }

    if has_flips:
        au = m["auroc_flip_global"].to_numpy(dtype=np.float64)
        i_au = int(np.nanargmax(au))
        peak_auroc = float(au[i_au])
        fc = float(m["mean_LD_flipped"].to_numpy(dtype=np.float64)[i_au])
        cc = float(m["mean_LD_clean"].to_numpy(dtype=np.float64)[i_au])
        allc = float(m["mean_LD_all"].to_numpy(dtype=np.float64)[i_au])
        floor = float(m["mean_LD_val_floor"].to_numpy(dtype=np.float64)[i_au])
        s.update({
            "peak_auroc_global": peak_auroc,
            "peak_auroc_round": int(rounds[i_au]),
            "auroc_within_obsneg_at_peak": float(
                m["auroc_flip_within_obsneg"].to_numpy(dtype=np.float64)[i_au]),
            "flipped_over_clean_ratio": (fc / cc) if cc > 0 else float("nan"),
            "LD_over_val_floor": (allc / floor) if floor > 0 else float("nan"),
            "detector_verdict": ("strong" if peak_auroc >= STRONG_AUROC
                                 else "informative" if peak_auroc >= INFORMATIVE_AUROC
                                 else "weak"),
        })
    else:
        s.update({k: None for k in (
            "peak_auroc_global", "peak_auroc_round", "auroc_within_obsneg_at_peak",
            "flipped_over_clean_ratio", "LD_over_val_floor")})
        s["detector_verdict"] = "n/a (no flips -- diversity floor only)"
    return s


def _log_comparison(config: str, summaries: list[dict]):
    """Write compare_summary.csv and log the per-scenario table + the overall verdict."""
    df = pd.DataFrame(summaries)
    out_csv = codis_run.OUTPUT_ROOT / config / "compare_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, float_format="%.6g")

    logger.info("=" * 96)
    logger.info("CoDis discrepancy [config=%s] -- is L_D big enough to matter, and does it rank flips?",
                config)
    logger.info("=" * 96)
    for s in summaries:
        logger.info(
            "  %-14s peak L_D=%-9s @r%-5s (%-13s) | flip-AUROC peak=%s @r%s within_obsneg=%s | "
            "flip/clean=%s  L_D/floor=%s | model val AUCPR=%s",
            s["scenario"], _fmt(s["peak_LD"], "%.2e"), s["peak_LD_round"], s["magnitude_verdict"],
            _fmt(s["peak_auroc_global"]), s["peak_auroc_round"] if s["peak_auroc_round"] else "-",
            _fmt(s["auroc_within_obsneg_at_peak"]), _fmt(s["flipped_over_clean_ratio"], "%.2f"),
            _fmt(s["LD_over_val_floor"], "%.2f"), _fmt(s["model_aucpr_val_max"], "%.4f"),
        )

    flip = [s for s in summaries if s["has_flips"]]
    logger.info("-" * 96)
    if not flip:
        logger.info("VERDICT: only no-flip (baseline) scenarios present -- nothing to detect. "
                    "Re-run with NAR1/NNAR scenarios for the magnitude+detector verdict.")
        logger.info("Wrote %s", out_csv)
        return

    max_auroc = max(s["peak_auroc_global"] for s in flip)
    max_ld = max(s["peak_LD"] for s in flip)
    tiny = max_ld < LD_NEGLIGIBLE
    strong = max_auroc >= STRONG_AUROC
    informative = max_auroc >= INFORMATIVE_AUROC

    if tiny and strong:
        verdict = (
            "STRONG-BUT-TINY. Across flip scenarios L_D ranks the injected flips well "
            "(peak AUROC=%.3f) yet its magnitude is orders below the BCE loss scale "
            "(peak L_D=%.2e << L_C ~ 1e-2). The raw CoDis joint loss L_J = L_C - alpha*L_D is "
            "therefore dominated by L_C and `codis` degenerates to two-booster co-teaching "
            "small-loss selection; the z-standardised `codis_norm` is REQUIRED to surface the "
            "discrepancy. This is the documented finding." % (max_auroc, max_ld))
    elif strong and not tiny:
        verdict = ("USABLE RAW. L_D is both a strong flip detector (peak AUROC=%.3f) AND "
                   "non-negligible in magnitude (peak L_D=%.2e); raw `codis` can exploit it "
                   "without standardisation." % (max_auroc, max_ld))
    elif tiny and not informative:
        verdict = ("UNINFORMATIVE. L_D is tiny (peak L_D=%.2e) AND a weak flip detector "
                   "(peak AUROC=%.3f): the seed-pool discrepancy carries little signal on "
                   "XGBoost; even `codis_norm` has little to amplify." % (max_ld, max_auroc))
    else:
        verdict = ("MIXED. peak flip-AUROC=%.3f (informative), peak L_D=%.2e (%s). Inspect the "
                   "per-scenario table before relying on the discrepancy term."
                   % (max_auroc, max_ld, "tiny" if tiny else "non-negligible"))
    logger.info("VERDICT: %s", verdict)
    logger.info("Wrote %s", out_csv)


# =========================================================
# PLOTS
# =========================================================

def _plot_scenario(config: str, label: str) -> pd.DataFrame | None:
    """Render the per-scenario figures; return the loaded metrics (for the compare step)."""
    out_dir = codis_run.OUTPUT_ROOT / config / label
    metrics_path = out_dir / "per_round_metrics.csv"
    sample_path = out_dir / "per_sample_js.parquet"
    if not metrics_path.exists():
        logger.warning("[%s | %s] missing %s — run the diagnostic first; skipping.",
                       config, label, metrics_path)
        return None

    metrics = pd.read_csv(metrics_path)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    _plot_round_vs_ld(metrics, plots_dir / "round_vs_LD.png")
    _plot_auroc_vs_round(metrics, plots_dir / "auroc_vs_round.png")
    if sample_path.exists():
        _plot_ld_hist(pd.read_parquet(sample_path), metrics,
                      plots_dir / "LD_hist_flipped_vs_clean.png")
    logger.info("[%s | %s] plots -> %s", config, label, plots_dir)
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Compare (verdict) + plot the CoDis discrepancy diagnostic.")
    parser.add_argument("--scenarios", default=DEFAULT_SCENARIOS,
                        help="Comma-separated scenario tokens (default: %(default)s).")
    parser.add_argument("--config", default="default",
                        help="Param preset folder to read (default: %(default)s).")
    datasets.add_data_argument(parser)
    args = parser.parse_args()
    codis_run.set_dataset(args.data)

    summaries = []
    for sc in scn.parse_scenario_list(args.scenarios):
        metrics = _plot_scenario(args.config, sc.label)
        if metrics is not None:
            summaries.append(_scenario_summary(metrics, sc.label))

    if summaries:
        _log_comparison(args.config, summaries)
    else:
        logger.warning("No scenarios with metrics found under config=%s; "
                       "run `python -m main.codis_discrepancy.run` first.", args.config)


if __name__ == "__main__":
    main()
