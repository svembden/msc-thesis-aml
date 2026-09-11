# main/analysis/figures.py
"""All Results figures: matplotlib -> paper/Figures/*.pdf.

Reads only the tidy CSVs written by `main.analysis.aggregate` (never the
DB), so it is cheap to iterate and trivially re-runnable after the
pending method reruns. Every figure also gets a PNG preview under
`data/out/analysis/preview/`.

Stale runs (pre-fix rows awaiting rerun, see `style.STALE_BEFORE`) are
drawn at low alpha in line charts and hatched in heatmaps — draft output
never silently presents superseded numbers as final.

Usage:
    python -m main.analysis.figures
    python -m main.analysis.figures --only degradation,overview
"""

from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import PowerNorm, TwoSlopeNorm, to_rgb
from matplotlib.lines import Line2D

from main.analysis import style
from utility import datasets
from utility.logger import get_logger

logger = get_logger(__name__)

PREVIEW_DIR = style.ANALYSIS_OUT / "preview"
STALE_ALPHA = 0.25

# Noise-family hues for the val-curve figure ONLY (method families own
# their hues everywhere else; these two codings never share a figure).
NOISE_FAMILY_COLOR = {
    "NCAR": "#2a78d6",
    "NAR1": "#e34948",
    "NNAR-NN": "#eda100",
    "NNAR-P": "#1baf7a",
}


# =========================================================
# SHARED HELPERS
# =========================================================

def _load(name: str) -> pd.DataFrame:
    path = style.ANALYSIS_OUT / name
    if not path.exists():
        raise FileNotFoundError(f"{path} missing — run main.analysis.aggregate first.")
    return pd.read_csv(path)


def _save(fig, name: str) -> None:
    style.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    pdf = style.FIGURES_DIR / f"{name}.pdf"
    fig.savefig(pdf)
    fig.savefig(PREVIEW_DIR / f"{name}.png", dpi=200)
    plt.close(fig)
    logger.info("Saved figure → %s", pdf)


def _text_color_for(cell_rgb) -> str:
    r, g, b = cell_rgb[:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return "#ffffff" if lum < 0.5 else style.INK_PRIMARY


def _stale_methods(results: pd.DataFrame, dataset: str) -> set[str]:
    d = results[(results["dataset"] == dataset) & results["stale"]]
    return set(d["method"].unique())


# =========================================================
# 1. DEGRADATION SMALL-MULTIPLES  (main text)
# =========================================================

def fig_degradation(results: pd.DataFrame, dataset: str) -> None:
    full = results[(results["dataset"] == dataset) & (results["budget"] == "full")]
    if full.empty:
        logger.warning("degradation[%s]: no data.", dataset)
        return
    stale_methods = _stale_methods(results, dataset)

    aucpr = full.set_index(["method", "scenario"])["test_aucpr"]
    baseline = {m: aucpr.get((m, style.BASELINE_LABEL), np.nan)
                for m in style.METHOD_ORDER}

    n_rows, n_cols = len(style.NOISE_FAMILY_ORDER), len(style.FAMILIES)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(6.8, 7.6), sharey=True, sharex="row",
    )

    for i, noise_fam in enumerate(style.NOISE_FAMILY_ORDER):
        levels = style.NOISE_LEVELS[noise_fam]
        xs = [0.0] + list(levels)
        for j, (fam_key, fam_name, methods) in enumerate(style.FAMILIES):
            ax = axes[i, j]
            # Grey plain-xgb reference in every panel.
            ref_ys = [baseline["xgb"]] + [
                aucpr.get(("xgb", style.scenario_label(noise_fam, lvl)), np.nan)
                for lvl in levels
            ]
            ax.plot(xs, ref_ys, color=style.XGB_REF_COLOR, linewidth=1.0,
                    zorder=1.5, solid_capstyle="round")
            for method in methods:
                ys = [baseline[method]] + [
                    aucpr.get((method, style.scenario_label(noise_fam, lvl)), np.nan)
                    for lvl in levels
                ]
                if np.all(np.isnan(ys)):
                    continue
                alpha = STALE_ALPHA if method in stale_methods else 1.0
                ax.plot(
                    xs, ys,
                    color=style.method_color(method),
                    linestyle=style.METHOD_LINESTYLE[method],
                    alpha=alpha, zorder=2,
                )
            ax.set_xticks(xs)
            ax.set_xticklabels(
                ["0"] + [f"{l:.2f}".lstrip("0") for l in levels],
                fontsize=5, rotation=90,
            )
            ax.tick_params(length=2)
            if i == 0:
                ax.set_title(style.FAMILY_SHORT[fam_key], fontsize=6.5)
            if j == 0:
                ax.set_ylabel(f"Test {style.METRIC_LABEL}")
            if i == n_rows - 1:
                # Per-column legend strip below the grid (proxy handles so
                # stale alpha carries over without touching the data lines).
                handles = [
                    Line2D([], [],
                           color=style.method_color(m),
                           linestyle=style.METHOD_LINESTYLE[m],
                           alpha=STALE_ALPHA if m in stale_methods else 1.0,
                           label=style.METHOD_DISPLAY[m] +
                                 ("*" if m in stale_methods else ""))
                    for m in methods
                ]
                ax.legend(handles=handles, fontsize=5, handlelength=1.8,
                          labelspacing=0.3, borderaxespad=0.0,
                          loc="upper center", bbox_to_anchor=(0.5, -0.30))

    fig.suptitle(
        f"{style.DATASET_DISPLAY[dataset]} — test {style.METRIC_LABEL} vs noise "
        "level (full budget); grey line = plain XGB reference",
        fontsize=8.5, y=1.005,
    )
    fig.tight_layout(rect=(0.015, 0.10, 1, 0.985), h_pad=1.4, w_pad=0.4)
    # Row labels AFTER tight_layout so axis positions are final.
    for i, noise_fam in enumerate(style.NOISE_FAMILY_ORDER):
        pos = axes[i, 0].get_position()
        fig.text(0.005, pos.y1 + 0.003, noise_fam, fontsize=8,
                 fontweight="bold", color=style.INK_PRIMARY,
                 va="bottom", ha="left")
    _save(fig, f"degradation_{dataset}")


# =========================================================
# 2. OVERVIEW HEATMAP  (main text)
# =========================================================

def fig_overview(results: pd.DataFrame, dataset: str) -> None:
    full = results[(results["dataset"] == dataset) & (results["budget"] == "full")]
    if full.empty:
        logger.warning("overview[%s]: no data.", dataset)
        return

    methods = list(style.METHOD_ORDER)
    scenarios = list(style.SCENARIO_ORDER)
    ret = full.pivot(index="method", columns="scenario", values="retention") \
              .reindex(index=methods, columns=scenarios)
    raw = full.pivot(index="method", columns="scenario", values="test_aucpr") \
              .reindex(index=methods, columns=scenarios)
    stale = full.pivot(index="method", columns="scenario", values="stale") \
                .reindex(index=methods, columns=scenarios).fillna(False)

    cmap = style.diverging_cmap()
    norm = TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=1.25)

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    data = np.clip(ret.to_numpy(dtype=float), 0.0, 1.25)
    mesh = ax.imshow(data, cmap=cmap, norm=norm, aspect="auto",
                     interpolation="nearest")

    for r in range(len(methods)):
        for c in range(len(scenarios)):
            v_ret, v_raw = ret.iat[r, c], raw.iat[r, c]
            if np.isnan(v_raw):
                ax.text(c, r, "–", ha="center", va="center",
                        fontsize=5.5, color=style.INK_MUTED)
                continue
            if bool(stale.iat[r, c]):
                ax.add_patch(plt.Rectangle(
                    (c - 0.5, r - 0.5), 1, 1, fill=False,
                    hatch="////", linewidth=0,
                    edgecolor=style.STALE_HATCH_COLOR,
                ))
            cell_rgb = cmap(norm(np.clip(v_ret, 0.0, 1.25)))
            ax.text(c, r, f"{v_raw:.2f}".lstrip("0") or "0",
                    ha="center", va="center", fontsize=5,
                    color=_text_color_for(cell_rgb))

    ax.set_xticks(range(len(scenarios)))
    ax.set_xticklabels(
        ["base"] + [s.split("_")[-1].lstrip("0") for s in scenarios[1:]],
        fontsize=6,
    )
    # Noise-family group headers + separators.
    bounds = [1]
    for fam in style.NOISE_FAMILY_ORDER:
        n = len(style.NOISE_LEVELS[fam])
        center = bounds[-1] + n / 2 - 0.5
        ax.text(center, -1.1, fam, ha="center", va="bottom", fontsize=7,
                fontweight="bold", color=style.INK_PRIMARY)
        bounds.append(bounds[-1] + n)
    for b in bounds[:-1]:
        ax.axvline(b - 0.5, color="white", linewidth=1.2)

    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([style.METHOD_DISPLAY[m] for m in methods], fontsize=6.5)
    for tick, m in zip(ax.get_yticklabels(), methods):
        tick.set_color(style.method_color(m))
    fam_sizes = np.cumsum([len(f[2]) for f in style.FAMILIES])
    for b in fam_sizes[:-1]:
        ax.axhline(b - 0.5, color="white", linewidth=1.2)

    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(mesh, ax=ax, fraction=0.025, pad=0.01)
    cbar.set_label(f"test {style.METRIC_LABEL} retention vs own clean baseline",
                   fontsize=6.5)
    cbar.ax.tick_params(labelsize=6)
    cbar.outline.set_visible(False)

    ax.set_title(
        f"{style.DATASET_DISPLAY[dataset]} — cell number = test "
        f"{style.METRIC_LABEL} (full budget)",
        fontsize=8, pad=22,
    )
    fig.tight_layout()
    _save(fig, f"overview_{dataset}")


# =========================================================
# 3. FULL-BUDGET vs OPT DUMBBELL  (main text)
# =========================================================

def fig_fullopt_dumbbell(results: pd.DataFrame) -> None:
    noise = results[results["scenario"] != style.BASELINE_LABEL]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 4.6), sharey=True)

    for ax, dataset in zip(axes, datasets.VALID_DATASETS):
        d = noise[noise["dataset"] == dataset]
        stale_methods = _stale_methods(results, dataset)
        # Mean over the noise scenarios present in BOTH budget variants,
        # so full/opt means are computed on identical scenario sets.
        both = d.pivot_table(index=["method", "scenario"], columns="budget",
                             values="test_aucpr")
        if "opt" not in both.columns:
            ax.text(0.5, 0.5, "opt rescore pending", transform=ax.transAxes,
                    ha="center", va="center", color=style.INK_MUTED)
            ax.set_title(style.DATASET_DISPLAY[dataset], fontsize=8)
            ax.set_xticks([])
            continue
        both = both.dropna(subset=["full", "opt"])
        means = both.groupby("method").mean()

        ys = np.arange(len(style.METHOD_ORDER))[::-1]
        for y, method in zip(ys, style.METHOD_ORDER):
            if method not in means.index:
                continue
            m_full, m_opt = means.loc[method, "full"], means.loc[method, "opt"]
            color = style.method_color(method)
            alpha = STALE_ALPHA if method in stale_methods else 1.0
            ax.plot([m_full, m_opt], [y, y], color=color, linewidth=1.1,
                    alpha=alpha, zorder=2)
            ax.plot(m_full, y, "o", color=color, markersize=4.5,
                    alpha=alpha, zorder=3)
            ax.plot(m_opt, y, "o", markerfacecolor="white",
                    markeredgecolor=color, markeredgewidth=1.1,
                    markersize=4.5, alpha=alpha, zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels(
            [style.METHOD_DISPLAY[m] +
             ("*" if m in _stale_methods(results, dataset) else "")
             for m in style.METHOD_ORDER], fontsize=6.5,
        )
        for tick, m in zip(ax.get_yticklabels(), style.METHOD_ORDER):
            tick.set_color(style.method_color(m))
        ax.set_xlabel(f"mean test {style.METRIC_LABEL} over noise scenarios")
        ax.set_title(style.DATASET_DISPLAY[dataset], fontsize=8)

    handles = [
        Line2D([], [], marker="o", linestyle="", color=style.INK_SECONDARY,
               markersize=4.5, label="full budget"),
        Line2D([], [], marker="o", linestyle="", markerfacecolor="white",
               markeredgecolor=style.INK_SECONDARY, markeredgewidth=1.1,
               markersize=4.5, label="post-hoc optimal"),
    ]
    fig.legend(handles=handles, ncol=2, loc="lower center", fontsize=6.5,
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Fixed-budget vs post-hoc optimal stopping",
                 fontsize=8.5)
    fig.tight_layout(rect=(0, 0.045, 1, 0.97))
    _save(fig, "fullopt_dumbbell")


# =========================================================
# 4. VAL-DRIFT HEATMAP  (main text, supports the full-vs-opt story)
# =========================================================

def fig_drift_heatmap(drift: pd.DataFrame, results: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 4.8), sharey=True)
    cmap = style.sequential_cmap()
    norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=1.0)
    methods = list(style.METHOD_ORDER)
    scenarios = list(style.SCENARIO_ORDER)
    mesh = None

    for ax, dataset in zip(axes, datasets.VALID_DATASETS):
        d = drift[drift["dataset"] == dataset]
        stale_methods = _stale_methods(results, dataset)
        mat = d.pivot(index="method", columns="scenario", values="rel_drift") \
               .reindex(index=methods, columns=scenarios)
        mesh = ax.imshow(np.clip(mat.to_numpy(dtype=float), 0, 1),
                         cmap=cmap, norm=norm, aspect="auto",
                         interpolation="nearest")
        for r, m in enumerate(methods):
            for c in range(len(scenarios)):
                if np.isnan(mat.iat[r, c]):
                    ax.text(c, r, "–", ha="center", va="center",
                            fontsize=5.5, color=style.INK_MUTED)
                elif m in stale_methods:
                    ax.add_patch(plt.Rectangle(
                        (c - 0.5, r - 0.5), 1, 1, fill=False, hatch="////",
                        linewidth=0, edgecolor=style.STALE_HATCH_COLOR,
                    ))
        ax.set_xticks(range(len(scenarios)))
        ax.set_xticklabels(
            ["base"] + [s.split("_")[-1].lstrip("0") for s in scenarios[1:]],
            fontsize=5.5, rotation=90,
        )
        bounds = [1]
        for fam in style.NOISE_FAMILY_ORDER:
            n = len(style.NOISE_LEVELS[fam])
            ax.text(bounds[-1] + n / 2 - 0.5, -1.15, fam, ha="center",
                    va="bottom", fontsize=5.5, fontweight="bold")
            bounds.append(bounds[-1] + n)
        for b in bounds[:-1]:
            ax.axvline(b - 0.5, color="white", linewidth=1.2)
        fam_sizes = np.cumsum([len(f[2]) for f in style.FAMILIES])
        for b in fam_sizes[:-1]:
            ax.axhline(b - 0.5, color="white", linewidth=1.2)
        ax.grid(False)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(style.DATASET_DISPLAY[dataset], fontsize=8, pad=20)

    axes[0].set_yticks(range(len(methods)))
    axes[0].set_yticklabels([style.METHOD_DISPLAY[m] for m in methods],
                            fontsize=6.5)
    for tick, m in zip(axes[0].get_yticklabels(), methods):
        tick.set_color(style.method_color(m))

    cbar = fig.colorbar(mesh, ax=axes, fraction=0.02, pad=0.01)
    cbar.set_label(f"relative val-{style.METRIC_LABEL} drift, "
                   "(peak − final) / peak", fontsize=6.5)
    cbar.ax.tick_params(labelsize=6)
    cbar.outline.set_visible(False)
    fig.suptitle("Validation drift from peak to the fixed budget",
                 fontsize=8.5)
    _save(fig, "drift_heatmap")


# =========================================================
# 5. CROSS-DATASET RANKING SLOPE CHART  (headline)
# =========================================================

_LABEL_FS = 6.5  # slope-chart direct-label font size (pts)


def _min_label_gap(ax, pad_pts=3.5):
    """One label's line height (font + padding) converted to y-data units.

    Must be called on the FINAL geometry (after sharey has widened the
    limits and tight_layout has resized the axes) or the gap under-counts.
    """
    y0, y1 = ax.get_ylim()
    axes_h_pts = ax.get_position().height * ax.figure.get_size_inches()[1] * 72.0
    return (_LABEL_FS + pad_pts) * abs(y1 - y0) / axes_h_pts


def _place_labels(ax, x, items, ha):
    """Direct labels at their own endpoints, dodged apart only on collision.

    Even slotting over the full range displaced labels by up to ~4 rank
    units wherever the data clustered (labels fanned out into empty
    stretches). Instead, minimise total displacement subject to
    consecutive labels sitting >= one line height apart: substituting
    z_i = y_i - i*gap turns that into isotonic regression, solved by
    pool-adjacent-violators (each merged block takes its mean). Labels
    hug their markers, and a thin leader covers the residual offset.
    """
    items = sorted(items, key=lambda t: t[0])
    ys = np.array([t[0] for t in items], dtype=float)
    gap = _min_label_gap(ax)
    z = ys - gap * np.arange(len(ys))
    blocks = []  # [sum, count] per merged block
    for v in z:
        blocks.append([v, 1])
        while len(blocks) > 1 and                 blocks[-2][0] * blocks[-1][1] >= blocks[-1][0] * blocks[-2][1]:
            s, c = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += c
    fitted = np.concatenate([np.full(c, s / c) for s, c in blocks])
    slots = fitted + gap * np.arange(len(ys))
    for y_text, (y, label, color, alpha) in zip(slots, items):
        text_alpha = max(alpha, 0.45)
        ax.annotate(
            label, xy=(x, y), xytext=(x + (0.06 if ha == "left" else -0.06), y_text),
            fontsize=_LABEL_FS, color=color, alpha=text_alpha,
            va="center", ha=ha, zorder=4,
            arrowprops=dict(arrowstyle="-", linewidth=0.4, color=color,
                            alpha=text_alpha * 0.75, shrinkA=1.5, shrinkB=1.5,
                            connectionstyle="arc3,rad=0"),
        )


def fig_ranking_slope(summary: pd.DataFrame) -> None:
    # 7.2in tall: 19 direct labels need ~11pt each; the figure is
    # width-scaled in the paper, so height is the free dimension.
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 7.2), sharey=True)
    budgets = (("full", "Full budget"), ("opt", "Post-hoc optimal"))

    pending_labels = []
    for ax, (budget, title) in zip(axes, budgets):
        d = summary[summary["budget"] == budget]
        left = d[d["dataset"] == "hi_small"].set_index("method")
        right = d[d["dataset"] == "elliptic"].set_index("method")
        if left.empty or right.empty:
            ax.text(0.5, 0.5, "rescore pending", transform=ax.transAxes,
                    ha="center", va="center", color=style.INK_MUTED)
            ax.set_title(title, fontsize=8)
            ax.set_xticks([])
            continue
        l_items, r_items = [], []
        for method in style.METHOD_ORDER:
            if method not in left.index or method not in right.index:
                continue
            y0 = float(left.loc[method, "mean_rank"])
            y1 = float(right.loc[method, "mean_rank"])
            color = style.method_color(method)
            stale = bool(left.loc[method, "any_stale"]) or \
                bool(right.loc[method, "any_stale"])
            alpha = STALE_ALPHA if stale else 0.9
            ax.plot([0, 1], [y0, y1], color=color, alpha=alpha, linewidth=1.2,
                    linestyle=style.METHOD_LINESTYLE[method], zorder=2)
            ax.plot([0, 1], [y0, y1], "o", color=color, alpha=alpha,
                    markersize=3.5, zorder=3)
            name = style.METHOD_DISPLAY[method] + ("*" if stale else "")
            l_items.append((y0, name, color, alpha))
            r_items.append((y1, name, color, alpha))
        pending_labels.append((ax, l_items, r_items))
        ax.set_xlim(-0.55, 1.55)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([style.DATASET_DISPLAY["hi_small"],
                            style.DATASET_DISPLAY["elliptic"]], fontsize=7.5)
        ax.invert_yaxis() if not ax.yaxis_inverted() else None
        ax.set_title(title, fontsize=8)
        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel("mean rank over noise scenarios (1 = best)")
    fig.suptitle(
        f"Cross-dataset robustness ranking by test {style.METRIC_LABEL}",
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    # Place labels only now: sharey widens the ylim when the second panel
    # plots and tight_layout resizes the axes, so the collision gap must
    # be measured on the final geometry (in-loop placement squeezed the
    # first panel's labels to ~7pt spacing).
    for ax, l_items, r_items in pending_labels:
        _place_labels(ax, 0, l_items, ha="right")
        _place_labels(ax, 1, r_items, ha="left")
    _save(fig, "ranking_slope")


# =========================================================
# 6. PER-METHOD VAL CURVES  (appendix)
# =========================================================

def fig_valcurves(curves: pd.DataFrame, results: pd.DataFrame, dataset: str) -> None:
    d = curves[curves["dataset"] == dataset]
    stale_methods = _stale_methods(results, dataset)
    n_cols, n_rows = 4, 5
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.8, 8.6),
                             sharex=True, sharey=True)
    flat = axes.ravel()

    for ax, method in zip(flat, style.METHOD_ORDER):
        md = d[d["method"] == method]
        stale = method in stale_methods
        title = style.METHOD_DISPLAY[method] + (" (pre-fix)" if stale else "")
        ax.set_title(title, fontsize=7,
                     color=style.INK_MUTED if stale else style.INK_PRIMARY)
        if md.empty:
            ax.text(0.5, 0.5, "no artifacts\n(rerun pending)",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=6.5, color=style.INK_MUTED)
            continue
        base_alpha = STALE_ALPHA if stale else 1.0
        for scenario, sd in md.groupby("scenario"):
            sd = sd.sort_values("iteration")
            noise_fam = sd["noise_method"].iloc[0]
            if scenario == style.BASELINE_LABEL:
                color, alpha = style.XGB_REF_COLOR, 1.0
            else:
                color = NOISE_FAMILY_COLOR[noise_fam]
                levels = style.NOISE_LEVELS[noise_fam]
                pos = levels.index(sd["noise_level"].iloc[0])
                alpha = float(np.linspace(0.4, 1.0, len(levels))[pos])
            ax.plot(sd["frac_budget"], sd["val_aucpr"], color=color,
                    alpha=alpha * base_alpha, linewidth=0.9, zorder=2)
            opt_pt = sd[sd["is_opt"]]
            if not opt_pt.empty:
                ax.plot(opt_pt["frac_budget"], opt_pt["val_aucpr"], "o",
                        color=color, alpha=alpha * base_alpha,
                        markersize=2.2, zorder=3)
        ax.tick_params(length=2)

    for ax in flat[len(style.METHOD_ORDER):]:
        ax.axis("off")
    for ax in axes[-1, :]:
        ax.set_xlabel("fraction of budget", fontsize=6.5)
    for ax in axes[:, 0]:
        ax.set_ylabel(f"val {style.METRIC_LABEL}", fontsize=6.5)

    handles = [Line2D([], [], color=style.XGB_REF_COLOR, label="baseline")] + [
        Line2D([], [], color=c, label=f)
        for f, c in NOISE_FAMILY_COLOR.items()
    ] + [Line2D([], [], marker="o", linestyle="", color=style.INK_SECONDARY,
                markersize=3, label="val-argmax")]
    fig.legend(handles=handles, ncol=6, loc="lower center", fontsize=6.5,
               frameon=False, bbox_to_anchor=(0.5, -0.005))
    budget = 2500 if dataset == "hi_small" else 800
    fig.suptitle(
        f"{style.DATASET_DISPLAY[dataset]} — per-round validation "
        f"{style.METRIC_LABEL} (budget = {budget} rounds; line opacity "
        "increases with noise level)", fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    _save(fig, f"valcurves_{dataset}")


# =========================================================
# 7. CALIBRATION  (appendix; data from main.analysis.calibration)
# =========================================================

RELIABILITY_SCENARIOS = ("baseline", "NAR1_0.50", "NNAR-NN_0.30")
MIN_BIN_N = 20


def _load_calibration(dataset: str, name: str) -> pd.DataFrame | None:
    path = style.dataset_analysis_dir(dataset) / name
    if not path.exists():
        logger.warning("%s missing — run main.analysis.calibration --data %s.",
                       path, dataset)
        return None
    return pd.read_csv(path)


def fig_reliability(results: pd.DataFrame, dataset: str) -> None:
    bins = _load_calibration(dataset, "calibration_bins.csv")
    if bins is None:
        return
    stale_methods = _stale_methods(results, dataset)
    n_rows, n_cols = len(RELIABILITY_SCENARIOS), len(style.FAMILIES)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.8, 4.6),
                             sharex=True, sharey=True)

    for i, scenario in enumerate(RELIABILITY_SCENARIOS):
        sd = bins[(bins["scenario"] == scenario) & (bins["n"] >= MIN_BIN_N)]
        for j, (fam_key, _, methods) in enumerate(style.FAMILIES):
            ax = axes[i, j]
            ax.plot([0, 1], [0, 1], color=style.GRID_COLOR, linewidth=0.8,
                    zorder=1)
            for method in methods:
                md = sd[sd["method"] == method].sort_values("bin")
                if md.empty:
                    continue
                alpha = STALE_ALPHA if method in stale_methods else 1.0
                ax.plot(md["mean_p"], md["n_pos"] / md["n"],
                        color=style.method_color(method),
                        linestyle=style.METHOD_LINESTYLE[method],
                        marker="o", markersize=2, alpha=alpha,
                        linewidth=0.9, zorder=2)
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(-0.03, 1.03)
            ax.tick_params(length=2, labelsize=5.5)
            if i == 0:
                ax.set_title(style.FAMILY_SHORT[fam_key], fontsize=6)
            if j == 0:
                ax.set_ylabel(_esc_label(scenario) + "\nobs. pos. fraction",
                              fontsize=5.5)
            if i == n_rows - 1:
                ax.set_xlabel("mean predicted p", fontsize=5.5)

    fig.suptitle(
        f"{style.DATASET_DISPLAY[dataset]} — test-set reliability curves "
        f"(full-budget scores; bins with n ≥ {MIN_BIN_N})", fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=0.8, w_pad=0.4)
    _save(fig, f"reliability_{dataset}")


def _esc_label(scenario: str) -> str:
    return scenario.replace("_", " ")


def fig_ece(results: pd.DataFrame) -> None:
    frames = []
    for dataset in datasets.VALID_DATASETS:
        e = _load_calibration(dataset, "ece.csv")
        if e is not None:
            e["dataset"] = dataset
            frames.append(e)
    if not frames:
        return
    ece = pd.concat(frames, ignore_index=True)

    methods = list(style.METHOD_ORDER)
    scenarios = list(style.SCENARIO_ORDER)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 4.8), sharey=True)
    cmap = style.sequential_cmap()

    for ax, dataset in zip(axes, datasets.VALID_DATASETS):
        d = ece[ece["dataset"] == dataset]
        if d.empty:
            ax.text(0.5, 0.5, "calibration pending", transform=ax.transAxes,
                    ha="center", va="center", color=style.INK_MUTED)
            ax.set_title(style.DATASET_DISPLAY[dataset], fontsize=8)
            ax.set_xticks([])
            continue
        stale_methods = _stale_methods(results, dataset)
        mat = d.pivot(index="method", columns="scenario", values="ece") \
               .reindex(index=methods, columns=scenarios)
        arr = mat.to_numpy(dtype=float)
        vmax = np.nanquantile(arr, 0.98) if np.isfinite(arr).any() else 1.0
        mesh = ax.imshow(arr, cmap=cmap, vmin=0.0, vmax=vmax, aspect="auto",
                         interpolation="nearest")
        for r, m in enumerate(methods):
            for c in range(len(scenarios)):
                if np.isnan(arr[r, c]):
                    ax.text(c, r, "–", ha="center", va="center",
                            fontsize=5.5, color=style.INK_MUTED)
                elif m in stale_methods:
                    ax.add_patch(plt.Rectangle(
                        (c - 0.5, r - 0.5), 1, 1, fill=False, hatch="////",
                        linewidth=0, edgecolor=style.STALE_HATCH_COLOR,
                    ))
        ax.set_xticks(range(len(scenarios)))
        ax.set_xticklabels(
            ["base"] + [s.split("_")[-1].lstrip("0") for s in scenarios[1:]],
            fontsize=5.5, rotation=90,
        )
        bounds = [1]
        for fam in style.NOISE_FAMILY_ORDER:
            n = len(style.NOISE_LEVELS[fam])
            ax.text(bounds[-1] + n / 2 - 0.5, -1.15, fam, ha="center",
                    va="bottom", fontsize=5.5, fontweight="bold")
            bounds.append(bounds[-1] + n)
        for b in bounds[:-1]:
            ax.axvline(b - 0.5, color="white", linewidth=1.2)
        fam_sizes = np.cumsum([len(f[2]) for f in style.FAMILIES])
        for b in fam_sizes[:-1]:
            ax.axhline(b - 0.5, color="white", linewidth=1.2)
        ax.grid(False)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(style.DATASET_DISPLAY[dataset], fontsize=8, pad=20)
        cbar = fig.colorbar(mesh, ax=ax, fraction=0.035, pad=0.02)
        cbar.ax.tick_params(labelsize=5.5)
        cbar.outline.set_visible(False)
        cbar.formatter.set_powerlimits((0, 0))

    axes[0].set_yticks(range(len(methods)))
    axes[0].set_yticklabels([style.METHOD_DISPLAY[m] for m in methods],
                            fontsize=6.5)
    for tick, m in zip(axes[0].get_yticklabels(), methods):
        tick.set_color(style.method_color(m))
    fig.suptitle("Expected calibration error on the clean test set "
                 "(per-dataset color scale)",
                 fontsize=8.5)
    _save(fig, "ece_heatmap")


# =========================================================
# MAIN
# =========================================================

ALL_FIGURES = ("degradation", "overview", "dumbbell", "drift", "slope",
               "valcurves", "reliability", "ece")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--only", help="Comma-separated subset of: "
                        + ",".join(ALL_FIGURES))
    args = parser.parse_args()
    wanted = set(args.only.split(",")) if args.only else set(ALL_FIGURES)
    unknown = wanted - set(ALL_FIGURES)
    if unknown:
        parser.error(f"unknown figure(s): {sorted(unknown)}")

    style.apply_rcparams()
    results = _load("results_long.csv")

    if "degradation" in wanted or "overview" in wanted:
        for dataset in datasets.VALID_DATASETS:
            if "degradation" in wanted:
                fig_degradation(results, dataset)
            if "overview" in wanted:
                fig_overview(results, dataset)
    if "dumbbell" in wanted:
        fig_fullopt_dumbbell(results)
    if "drift" in wanted:
        fig_drift_heatmap(_load("drift.csv"), results)
    if "slope" in wanted:
        fig_ranking_slope(_load("ranking_summary.csv"))
    if "valcurves" in wanted:
        curves = _load("val_curves.csv")
        for dataset in datasets.VALID_DATASETS:
            fig_valcurves(curves, results, dataset)
    if "reliability" in wanted:
        for dataset in datasets.VALID_DATASETS:
            fig_reliability(results, dataset)
    if "ece" in wanted:
        fig_ece(results)

    logger.info("Figures done → %s (previews: %s)", style.FIGURES_DIR, PREVIEW_DIR)


if __name__ == "__main__":
    main()
