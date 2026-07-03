# A-Share Financial + GTJA190 Factor Strategy Research

## What This Repository Is

This repository documents a research workflow for building a monthly long-only A-share stock selection strategy using financial quality factors, GTJA190 price-volume factors, and LightGBM cross-sectional ranking.

The repository is designed as a methodological record: it explains how the data pipeline, factor system, modeling panel, portfolio construction, and execution backtest fit together. It does not redistribute licensed market or accounting datasets.

## Research Question

The central question is whether low-frequency financial quality information can help identify stocks with better future cross-sectional returns, and whether daily price-volume factors can improve the short-horizon ranking quality of that financial signal.

The model output is interpreted as a cross-sectional ranking score rather than a precise point forecast of individual stock returns.

## Strategy Overview

The workflow has two strategy layers:

1. A financial-quality baseline strategy. It constructs financial features from profitability, cash-flow quality, operating efficiency, and balance-sheet risk, then uses rolling Lasso/Ridge screening to build an interpretable composite score.
2. A GTJA190 + LightGBM enhanced strategy. It keeps the financial features and adds 190 implemented GTJA price-volume factors. LightGBM is trained walk-forward to rank stocks for the next monthly holding period.

Both strategies are evaluated as monthly long-only Top 20% portfolios. The formal execution backtest includes transaction costs, natural weight drift, ADV limits, multi-day execution, A-share round-lot constraints, and cash from unfilled orders.

## Repository Map

- `research/`: Python research code for data cleaning, factor calculation, modeling panels, strategies, and reporting.
- `tests/`: Unit tests using synthetic data and small fixtures.
- `docs/`: Public methodology notes and implementation references.
- `report/tables/`: Sanitized summary result tables used for public explanation.
- `scripts/audit_public_repo.py`: A publication audit that scans for private paths, raw data files, credentials, and course-specific wording.

## Data Availability

Licensed raw data and cleaned research panels are not included. Full reproduction requires a private archive following the directory contract in `docs/reproducibility_public.md`.

The public repository keeps the code and documents the expected data schema so that the workflow can be rebuilt by users who have equivalent licensed data access.

## Key Results

The final execution-aware comparison shows that the financial-only strategy is interpretable but not strong enough on its own after costs and execution constraints. The GTJA190 + LightGBM version keeps positive evidence after those constraints and outperforms both the financial baseline and the CSI 300 benchmark in the main sample.

The result tables in `report/tables/` provide compact public summaries. They are not a substitute for the private data archive and should be read as research evidence, not as investment advice.

## Reproducibility

Use `uv` to create the Python environment:

```powershell
uv sync
uv run pytest -q
```

To rebuild real-data outputs, prepare the private data archive described in `docs/reproducibility_public.md`, then run the pipeline stages in order: cleaning, GTJA factor store, monthly signal snapshots, modeling panel, financial strategy, LightGBM strategy, execution backtest, and reporting.

## Documentation

Start with:

- `docs/research_overview.md`
- `docs/data_pipeline_public.md`
- `docs/gtja190_operator_reference.md`
- `docs/gtja190_factor_handbook.md`
- `docs/modeling_and_backtest_public.md`
- `docs/reproducibility_public.md`

## Disclaimer

This repository is for research, learning, and workflow documentation only. It does not provide investment recommendations, return guarantees, or redistributable market data.
