# main/analysis/tables.py
"""Results tables: tidy CSVs -> paper/Tables/results_*.tex.

Emitted in the paper's existing house style (`\\begin{table}[H]`,
`\\caption{\\centering \\small ...}`, `\\resizebox`, plain tabular with
`\\hline\\hline`, dataset blocks as `\\multicolumn` header rows, best
cells in `\\textbf`). Stale runs (pending rerun) carry a `$^\\dagger$`
marker; the caption explains it.

    results_baseline.tex       clean-baseline performance, 19 methods x
                               {AUCPR full/opt, AUC, best-F1 point}
    results_ranking.tex        headline mean-rank table (full & opt)
    results_full_<dataset>.tex appendix landscape grid: test AUCPR per
                               method x scenario, full budget + post-hoc
                               optimal blocks (exact numbers behind the
                               overview heatmap; other metrics stay in
                               data/out/analysis/results_long.csv)

Usage:
    python -m main.analysis.tables
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from main.analysis import style
from utility import datasets
from utility.logger import get_logger

logger = get_logger(__name__)


def _load(name: str) -> pd.DataFrame:
    path = style.ANALYSIS_OUT / name
    if not path.exists():
        raise FileNotFoundError(f"{path} missing — run main.analysis.aggregate first.")
    return pd.read_csv(path)


def _esc(text: str) -> str:
    return text.replace("_", r"\_")


def _fmt(v, spec="%.4f") -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    return spec % v


def _write(name: str, lines: list[str]) -> None:
    style.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = style.TABLES_DIR / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote table → %s", path)


STALE_NOTE = (
    "Runs marked $^\\dagger$ predate the latest method fixes and await a "
    "rerun; their values are provisional."
)


def _stale_note(flags) -> str:
    """Caption legend for the dagger marker -- emitted only if a run is flagged."""
    return STALE_NOTE if bool(pd.Series(flags).any()) else ""


# =========================================================
# 1. CLEAN-BASELINE PERFORMANCE
# =========================================================

def table_baseline(results: pd.DataFrame) -> None:
    base = results[results["scenario"] == style.BASELINE_LABEL]
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{\centering \small Clean-baseline (no injected noise) test "
        r"performance of all 19 methods under the fixed training budget "
        r"(2500 rounds HI-Small, 800 Elliptic++). AUCPR$_{\mathrm{opt}}$ is "
        r"the same run rescored at the post-hoc validation-AUCPR-optimal "
        r"iteration. Threshold, precision and recall correspond to the "
        r"best-$F_1$ operating point. " + _stale_note(base["stale"]) + r"}",
        r"\label{tab:baseline_performance}",
        r"\resizebox{0.72\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrr}",
        r"\textbf{Method} & \textbf{AUCPR} & \textbf{AUCPR$_{\mathrm{opt}}$} & "
        r"\textbf{AUC} & \textbf{Best $F_1$} & \textbf{Thr.} & "
        r"\textbf{Prec.} & \textbf{Rec.} \\",
        r"\hline", r"\hline",
    ]
    for dataset in datasets.VALID_DATASETS:
        d = base[base["dataset"] == dataset]
        full = d[d["budget"] == "full"].set_index("method")
        opt = d[d["budget"] == "opt"].set_index("method")
        lines += ["\\\\", rf"\multicolumn{{8}}{{l}}{{\textbf{{{style.DATASET_DISPLAY[dataset]}}}}} \\"]
        best_aucpr = full["test_aucpr"].max()
        for m in style.METHOD_ORDER:
            if m not in full.index:
                continue
            r = full.loc[m]
            name = style.METHOD_DISPLAY[m] + ("$^\\dagger$" if r["stale"] else "")
            aucpr = _fmt(r["test_aucpr"])
            if r["test_aucpr"] == best_aucpr:
                aucpr = rf"\textbf{{{aucpr}}}"
            aucpr_opt = _fmt(opt.loc[m, "test_aucpr"]) if m in opt.index else "--"
            lines.append(
                f"{name} & {aucpr} & {aucpr_opt} & {_fmt(r['test_auc'])} & "
                f"{_fmt(r['best_f1'])} & {_fmt(r['best_f1_threshold'], '%.2f')} & "
                f"{_fmt(r['precision'])} & {_fmt(r['recall'])} \\\\"
            )
    lines += [r"\hline", r"\end{tabular}%", r"}", r"\end{table}"]
    _write("results_baseline.tex", lines)


# =========================================================
# 2. HEADLINE RANKING TABLE
# =========================================================

def table_ranking(summary: pd.DataFrame) -> None:
    def _mean_rank(dataset, budget):
        d = summary[(summary["dataset"] == dataset) & (summary["budget"] == budget)]
        return d.set_index("method")["mean_rank"], d.set_index("method")["any_stale"]

    hs_full, hs_stale = _mean_rank("hi_small", "full")
    el_full, el_stale = _mean_rank("elliptic", "full")
    hs_opt, _ = _mean_rank("hi_small", "opt")
    el_opt, _ = _mean_rank("elliptic", "opt")

    rows = []
    for m in style.METHOD_ORDER:
        if m not in hs_full.index or m not in el_full.index:
            continue
        overall_full = (hs_full[m] + el_full[m]) / 2
        has_opt = m in hs_opt.index and m in el_opt.index
        overall_opt = (hs_opt[m] + el_opt[m]) / 2 if has_opt else np.nan
        stale = bool(hs_stale.get(m, False)) or bool(el_stale.get(m, False))
        rows.append((m, hs_full[m], el_full[m], overall_full,
                     hs_opt.get(m, np.nan), el_opt.get(m, np.nan),
                     overall_opt, stale))
    rows.sort(key=lambda r: r[3])

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{\centering \small Cross-dataset robustness ranking. Cells "
        r"are the mean rank of each method's test AUCPR across the 15 noise "
        r"scenarios (1 = best of 19), per dataset and averaged (Overall); "
        r"methods are ordered by the full-budget Overall rank. The post-hoc "
        r"optimal block re-ranks the same runs at the "
        r"validation-AUCPR-optimal iteration. "
        + _stale_note(summary["any_stale"]) + r"}",
        r"\label{tab:ranking}",
        r"\resizebox{0.85\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrr}",
        r" & \multicolumn{3}{c}{\textbf{Full budget}} & "
        r"\multicolumn{3}{c}{\textbf{Post-hoc optimal}} \\",
        r"\textbf{Method} & \textbf{HI-Small} & \textbf{Elliptic} & "
        r"\textbf{Overall} & \textbf{HI-Small} & \textbf{Elliptic} & "
        r"\textbf{Overall} \\",
        r"\hline", r"\hline",
    ]
    best_full = min(r[3] for r in rows)
    for m, a, b, c, d, e, f, stale in rows:
        name = style.METHOD_DISPLAY[m] + ("$^\\dagger$" if stale else "")
        c_txt = _fmt(c, "%.2f")
        if c == best_full:
            c_txt = rf"\textbf{{{c_txt}}}"
        lines.append(
            f"{name} & {_fmt(a, '%.2f')} & {_fmt(b, '%.2f')} & {c_txt} & "
            f"{_fmt(d, '%.2f')} & {_fmt(e, '%.2f')} & {_fmt(f, '%.2f')} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}%", r"}", r"\end{table}"]
    _write("results_ranking.tex", lines)


# =========================================================
# 3. APPENDIX FULL GRIDS (landscape)
# =========================================================

def table_full(results: pd.DataFrame, dataset: str) -> None:
    d = results[results["dataset"] == dataset]
    scenarios = [s for s in style.SCENARIO_ORDER]
    stale_methods = set(d.loc[d["stale"], "method"])

    header_methods = " & ".join(
        rf"\rotatebox{{90}}{{{style.METHOD_DISPLAY[m]}"
        + ("$^\\dagger$" if m in stale_methods else "") + "}"
        for m in style.METHOD_ORDER
    )

    def _block(budget: str, title: str) -> list[str]:
        piv = d[d["budget"] == budget].pivot(
            index="scenario", columns="method", values="test_aucpr"
        ).reindex(index=scenarios, columns=list(style.METHOD_ORDER))
        if piv.isna().all().all():
            return [rf"\multicolumn{{20}}{{l}}{{\textbf{{{title}}} — rescore pending}} \\"]
        out = ["\\\\", rf"\multicolumn{{20}}{{l}}{{\textbf{{{title}}}}} \\"]
        for s in scenarios:
            row_vals = piv.loc[s]
            best = row_vals.max()
            cells = []
            for m in style.METHOD_ORDER:
                v = row_vals[m]
                txt = _fmt(v, "%.3f")
                if not np.isnan(v) and v == best:
                    txt = rf"\textbf{{{txt}}}"
                cells.append(txt)
            out.append(f"{_esc(s)} & " + " & ".join(cells) + r" \\")
        return out

    lines = [
        r"\begin{landscape}",
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{\centering \small Test AUCPR of every method under every "
        rf"noise scenario on {style.DATASET_DISPLAY[dataset]}, at the fixed "
        r"training budget (Full budget) and rescored at the post-hoc "
        r"validation-AUCPR-optimal iteration (Post-hoc optimal). Bold marks "
        r"the row-wise best method. `--' = run or artifact not available. "
        + _stale_note(d["stale"]) + r"}",
        rf"\label{{tab:results_full_{dataset}}}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{l" + "r" * len(style.METHOD_ORDER) + "}",
        r"\textbf{Scenario} & " + header_methods + r" \\",
        r"\hline", r"\hline",
    ]
    lines += _block("full", "Full budget")
    lines += _block("opt", "Post-hoc optimal")
    lines += [r"\hline", r"\end{tabular}%", r"}", r"\end{table}",
              r"\end{landscape}"]
    _write(f"results_full_{dataset}.tex", lines)


def main():
    results = _load("results_long.csv")
    summary = _load("ranking_summary.csv")
    table_baseline(results)
    table_ranking(summary)
    for dataset in datasets.VALID_DATASETS:
        table_full(results, dataset)
    logger.info("Tables done → %s", style.TABLES_DIR)


if __name__ == "__main__":
    main()
