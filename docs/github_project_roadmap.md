# GitHub Project Roadmap

## Stage 1: Public Boundary

Create a clean public repository directory separate from the private research workspace. Copy only code, tests, dependency files, public documentation, and sanitized summary tables. Exclude raw data, cleaned panels, report Word/PDF files, generated images, credentials, remote connection details, and local paths.

The publication boundary is enforced by `.gitignore` and `scripts/audit_public_repo.py`.

## Stage 2: Documentation Site Skeleton

Build the repository around a documentation-first structure. The README explains the project at a high level; `docs/README.md` acts as the documentation homepage; individual methodology documents explain the data pipeline, factor system, modeling, backtest, remote compute workflow, and reproduction contract.

## Stage 3: Factor System Documentation

Document the financial factors and the GTJA190 price-volume factor system in separate files. The financial factor document emphasizes economic interpretation and rolling feature selection. The GTJA documents explain primitive operators, field dependencies, implementation caveats, and the exclusion of Alpha030.

## Stage 4: Reproducibility Notes

Explain how a future private-data user can reproduce the workflow without publishing licensed datasets. The reproducibility document defines expected directories, rebuild order, validation checks, and known non-reproducible parts.

## Stage 5: GitHub Publication

Run the audit script, inspect git status, initialize the public repository, commit the curated files, and only then add a GitHub remote. The first push should contain a readable README and no private data artifacts.

## Stage 6: Future Extensions

Possible future work includes a more complete factor formula browser, additional benchmark comparisons, parameter sensitivity checks for transaction costs and ADV limits, and a lightweight documentation site built from the Markdown files.
