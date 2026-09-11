# main/analysis/style.py
"""Single source of truth for the results presentation.

Method families, display names, colors, line styles, scenario ordering,
metric naming, staleness cutoffs and shared output paths. Every figure
and table module imports from here so the paper stays visually and
terminologically consistent.

The categorical palette is the dataviz reference palette (light mode) in
its validated fixed order — 7 family hues, adjacent-pair CVD deltaE >= 8,
verified with the palette validator. Within a family, variants are told
apart by LINE STYLE (solid / dashed / dash-dot / dotted), never by extra
hues, and the plain-xgb reference line is always the muted grey.
"""

from __future__ import annotations

from pathlib import Path

from utility import datasets

# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = datasets.PROJECT_ROOT
FIGURES_DIR = PROJECT_ROOT / "paper" / "Figures"
TABLES_DIR = PROJECT_ROOT / "paper" / "Tables"
ANALYSIS_OUT = PROJECT_ROOT / "data" / "out" / "analysis"  # cross-dataset tidy CSVs


def dataset_analysis_dir(dataset: str) -> Path:
    """`data/out/<dataset>/analysis/` (per-dataset derived CSVs)."""
    return datasets.out_root(dataset) / "analysis"


# =========================================================
# METHOD FAMILIES  (fixed presentation order)
# =========================================================

# (family_key, display_name, methods-in-registry-order)
FAMILIES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("baseline",     "Baselines",              ("xgb", "xgb_spw")),
    ("oversampling", "Oversampling",           ("smotenc", "smotenc_hybrid",
                                                "rsmote", "rsmote_hybrid")),
    ("cleaning",     "Label cleaning",         ("cl", "cl_spw")),
    ("selection",    "Sample selection",       ("cnlcu", "cnlcu_hard",
                                                "codis", "codis_norm")),
    ("trajectory",   "Trajectory/uncertainty", ("curvenet", "ulc")),
    ("conformal",    "Conformal",              ("citl", "citl_aml")),
    ("cbs",          "CBS & hybrid",           ("cbs", "cbs_aml", "cbs_citl")),
)

FAMILY_KEYS = tuple(f[0] for f in FAMILIES)
FAMILY_DISPLAY = {key: name for key, name, _ in FAMILIES}
# Compact titles for narrow small-multiple panels.
FAMILY_SHORT = {
    "baseline": "Baselines",
    "oversampling": "Oversampling",
    "cleaning": "Label cleaning",
    "selection": "Sample selection",
    "trajectory": "Traj./uncert.",
    "conformal": "Conformal",
    "cbs": "CBS & hybrid",
}
METHOD_ORDER = tuple(m for _, _, methods in FAMILIES for m in methods)
METHOD_FAMILY = {m: key for key, _, methods in FAMILIES for m in methods}

METHOD_DISPLAY = {
    "xgb": "XGB",
    "xgb_spw": "XGB-SPW",
    "smotenc": "SMOTE-NC",
    "smotenc_hybrid": "SMOTE-NC-H",
    "rsmote": "RSMOTE-NC",
    "rsmote_hybrid": "RSMOTE-NC-H",
    "cl": "CL",
    "cl_spw": "CL-SPW",
    "cnlcu": "CNLCU-soft",
    "cnlcu_hard": "CNLCU-hard",
    "codis": "CoDis",
    "codis_norm": "CoDis-norm",
    "curvenet": "CurveNet",
    "ulc": "ULC",
    "citl": "CitL",
    "citl_aml": "CitL-AML",
    "cbs": "CBS",
    "cbs_aml": "CBS-AML",
    "cbs_citl": "CBS-CitL",
}

DATASET_DISPLAY = {"hi_small": "HI-Small", "elliptic": "Elliptic++"}

# =========================================================
# COLOR (dataviz reference palette, light mode, fixed order)
# =========================================================

FAMILY_COLOR = {
    "baseline":     "#2a78d6",  # blue
    "oversampling": "#eb6834",  # orange
    "cleaning":     "#1baf7a",  # aqua
    "selection":    "#eda100",  # yellow
    "trajectory":   "#e87ba4",  # magenta
    "conformal":    "#008300",  # green
    "cbs":          "#4a3aa7",  # violet
}

# Muted grey for the plain-xgb reference line drawn in every panel, plus
# the chart-chrome inks shared by all figures.
XGB_REF_COLOR = "#898781"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID_COLOR = "#e1e0d9"
AXIS_COLOR = "#c3c2b7"
STALE_HATCH_COLOR = "#c3c2b7"

# Line style by position within the family (variant index).
_VARIANT_LINESTYLES = ("-", "--", "-.", ":")
METHOD_LINESTYLE = {
    m: _VARIANT_LINESTYLES[methods.index(m)]
    for _, _, methods in FAMILIES
    for m in methods
}


def method_color(method: str) -> str:
    return FAMILY_COLOR[METHOD_FAMILY[method]]


# Sequential blue ramp (magnitude: ECE, drift), light -> dark.
SEQUENTIAL_RAMP = (
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
    "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
)

# Diverging blue <-> red with a neutral grey midpoint (polarity: retention
# vs own baseline, where 1.0 = "as good as clean training").
DIVERGING_LOW = "#e34948"   # red pole  (worse than baseline)
DIVERGING_MID = "#f0efec"   # neutral
DIVERGING_HIGH = "#1c5cab"  # blue pole (at / above baseline)


def sequential_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("seq_blue", SEQUENTIAL_RAMP)


def diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        "div_red_blue", (DIVERGING_LOW, DIVERGING_MID, DIVERGING_HIGH)
    )


# =========================================================
# SCENARIOS
# =========================================================

METRIC_LABEL = "AUCPR"  # the paper standardizes on AUCPR (not "AUPRC")

# Presentation order of the noise families = the paper's corruption-table
# order (Data section, tab:noise_scenarios). NAR1 is the primary regime
# narratively, but the grid keeps the structural NCAR->NNAR ordering.
NOISE_FAMILY_ORDER = ("NCAR", "NAR1", "NNAR-NN", "NNAR-P")
NOISE_LEVELS = {
    "NCAR": (0.05, 0.10, 0.20, 0.30),
    "NAR1": (0.10, 0.30, 0.50, 0.70, 0.90),
    "NNAR-NN": (0.10, 0.20, 0.30),
    "NNAR-P": (0.10, 0.20, 0.30),
}

BASELINE_LABEL = "baseline"


def scenario_label(noise_method: str, noise_level: float) -> str:
    if noise_method == "NONE":
        return BASELINE_LABEL
    return f"{noise_method}_{noise_level:.2f}"


def scenario_order() -> tuple[str, ...]:
    """baseline + every corrupted scenario, in presentation order."""
    labels = [BASELINE_LABEL]
    for fam in NOISE_FAMILY_ORDER:
        labels.extend(scenario_label(fam, lvl) for lvl in NOISE_LEVELS[fam])
    return tuple(labels)


SCENARIO_ORDER = scenario_order()


def parse_scenario_dirname(name: str) -> tuple[str, float]:
    """'NNAR-NN_0.10' -> ('NNAR-NN', 0.1); 'baseline' -> ('NONE', 0.0)."""
    if name == BASELINE_LABEL:
        return "NONE", 0.0
    method, _, level = name.rpartition("_")
    return method, float(level)


# =========================================================
# STALENESS  (pending reruns — see notes/rerun_coverage_holes.ps1)
# =========================================================

# method_runs rows for these (dataset, method) pairs that finished BEFORE
# the cutoff predate the implemented method fixes: they exist in the DB
# but must be flagged (hatched in heatmaps, dropped from curves) until the
# pending `--rerun` sweeps replace them. Cutoffs sit just above the last
# known-bad write, so a rerun landing later the same day still reads as
# fresh; the failure direction is false-STALE, which is safe. After all
# reruns land, re-run aggregate/figures — nothing else to update.
STALE_BEFORE = {
    ("hi_small", "smotenc_hybrid"): "2026-06-01 00:00:00",
    ("hi_small", "ulc"):            "2026-07-01 00:00:00",
    ("hi_small", "cbs_aml"):        "2026-08-01 00:00:00",
    ("hi_small", "cbs_citl"):       "2026-08-01 00:00:00",
    ("elliptic", "cbs_aml"):        "2026-08-02 14:00:00",
    ("elliptic", "cbs_citl"):       "2026-08-02 14:00:00",
    ("elliptic", "ulc"):            "2026-08-02 14:00:00",
}


def is_stale(dataset: str, method: str, finished_at) -> bool:
    """True if the run predates its method's fix and awaits a rerun."""
    cutoff = STALE_BEFORE.get((dataset, method))
    if cutoff is None or finished_at is None:
        return False
    return str(finished_at) < cutoff


# =========================================================
# MATPLOTLIB DEFAULTS
# =========================================================

def apply_rcparams() -> None:
    """Paper-wide matplotlib style. Call once per figure script."""
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "font.family": "sans-serif",
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.edgecolor": AXIS_COLOR,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK_PRIMARY,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID_COLOR,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "lines.linewidth": 1.3,
        "lines.markersize": 3.5,
        "legend.frameon": False,
    })
