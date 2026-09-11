# main/analysis/
"""Results-presentation pipeline for the thesis Results section.

Reads the finished benchmark (method_runs + per-scenario artifacts) and
produces everything the paper's Results section shows:

    rescore_opt   test metrics at the post-hoc val-AUCPR-optimal iteration
                  (the one number the training pipeline never computed)
    aggregate     tidy cross-dataset CSVs (results_long, val_curves,
                  ranking, drift) under data/out/analysis/
    calibration   reliability bins + ECE from method_predictions
    figures       matplotlib -> paper/Figures/*.pdf
    tables        LaTeX     -> paper/Tables/results_*.tex

All entrypoints: `python -m main.analysis.<module> [--data ...]`.
Everything is idempotent and re-runnable after the pending method reruns.
"""
