# Public Repository File Policy

## Public Goal

This repository is intended to document and reproduce the research workflow of an A-share financial factor and GTJA190 enhanced long-only strategy. It is not intended to redistribute licensed market or accounting datasets.

## Public Files

- Research code under `research/`
- Tests under `tests/`
- Public documentation under `docs/`
- Project dependency files: `pyproject.toml`, `uv.lock`
- Sanitized README and public methodology notes
- Sanitized aggregate result tables that do not expose security-level raw panels

## Private Files

- Licensed raw market or accounting data
- Cleaned parquet, feather, CSV, Excel, or database panels
- Remote archive tar files
- API keys, passwords, cookies, SSH keys, and `.secrets/`
- Final submission Word/PDF files containing personal or course metadata
- Generated report images intended only for the private report package
- Any local path containing personal, school, account, or remote-container information

## Rule

When in doubt, keep the file private and document the expected private path in `docs/reproducibility_public.md`.

## Audit

Before publishing or pushing, run:

```powershell
python scripts/audit_public_repo.py
```

The audit is conservative. If it flags a file, either remove the file from the public repository or explicitly justify the exception in the script allow-list.
