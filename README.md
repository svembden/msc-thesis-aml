# MSc Thesis: Label-Noise-Robust Anti-Money-Laundering Detection

Benchmark of label-noise-robust training methods for AML detection (XGBoost-based), on two datasets,
IBM AML **HI-Small** and **Elliptic**, under synthetic label corruption (NCAR, NAR1, NNAR-NN, NNAR-P).

## Structure

| Path | Contents |
|---|---|
| `main/` | Benchmark: `orchestrator.py` (run a method over all noise scenarios), `methods/` (implementations), `sensitivity.py` + `*_discrepancy`/`*_dirty_val`/... (sensitivity harnesses), `analysis/` (tables and figures) |
| `utility/` | DB import, feature engineering, label corruption, dataset registry |
| `sql/` | Helper queries |
| `paper/`, `presentation/` | Final thesis and presentation (PDF) |
| `method papers/` | Reference papers for the implemented methods |
| `data/` | **Not in the repo** (too large); only `feature_list.csv` is tracked |

## Setup

```bash
python -m venv .venv && .venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

- PostgreSQL on `localhost:5432`; connection settings are in `utility/__init__.py`.
- Put the raw data in `data/raw/hi_small/` (`HI-Small_Trans.csv`, `HI-Small_accounts.csv`) and
  `data/raw/elliptic/` (`txs_features.csv`, `txs_classes.csv`, `txs_edgelist.csv`).

## Run

All entrypoints take `--data {hi_small,elliptic}` (default `hi_small`).

```bash
python -m utility.import_into_db                    # load HI-Small into Postgres (Elliptic: utility.elliptic.import_into_db)
python -m utility.calculate_features                # HI-Small feature pipeline
python -m utility.label_corruption --data hi_small  # create noisy-label scenarios
python -m main.orchestrator --method xgb            # train/evaluate one method on all scenarios
python -m main.sensitivity --data elliptic          # all sensitivity harnesses
python -m main.analysis.aggregate                   # tidy results CSVs
python -m main.analysis.figures                     # figures -> paper/Figures/
```

See the docstring of `main/orchestrator.py` for the list of methods (`--method ...`).

Developed on a 16 GB RAM laptop (AMD Ryzen 5 4800).
