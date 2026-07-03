from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

SKIP_DIR_PARTS = {
    ".git",
    ".secrets",
    ".venv",
    "data",
    "data_raw",
    "data_processed",
    "outputs",
    "generated",
    "tmp",
    "remote_archives",
    "quant_forge_studio",
    "__pycache__",
}

FORBIDDEN_SUFFIXES = {
    ".parquet",
    ".feather",
    ".arrow",
    ".duckdb",
    ".sqlite",
    ".db",
    ".xlsx",
    ".xls",
    ".zip",
    ".7z",
    ".tar",
    ".gz",
    ".docx",
    ".pdf",
}

TEXT_SUFFIXES = {".md", ".py", ".toml", ".txt", ".yml", ".yaml", ".json"}

SENSITIVE_TEXT_PATTERNS = [
    "api_key",
    "OPENAI_API_KEY",
    "PASTE_YOUR_API_KEY_HERE",
    "password",
    "cookie",
    ".secrets",
    "ssh -p",
    "root@",
    "autodl-container",
    "C:\\Users",
    "E:\\",
    "F:\\",
    "仅供",
    "课程作业",
    "作业要求",
    "为了完成作业",
]

ALLOWED_TEXT_HITS = {
    ("scripts/audit_public_repo.py", pattern) for pattern in SENSITIVE_TEXT_PATTERNS
} | {
    ("docs/public_repo_file_policy.md", ".secrets"),
    ("docs/public_repo_file_policy.md", "password"),
    ("docs/public_repo_file_policy.md", "cookie"),
}


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def should_skip(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    return bool(set(relative.parts) & SKIP_DIR_PARTS)


def is_forbidden_path(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    if path.suffix.lower() in FORBIDDEN_SUFFIXES:
        return True
    if relative.parts[:2] == ("report", "figures") and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg"}:
        return True
    return False


def scan_text(path: Path) -> list[str]:
    if path.suffix.lower() not in TEXT_SUFFIXES:
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    relative = rel(path)
    return [
        pattern
        for pattern in SENSITIVE_TEXT_PATTERNS
        if pattern in text and (relative, pattern) not in ALLOWED_TEXT_HITS
    ]


def main() -> int:
    path_findings: list[str] = []
    text_findings: list[str] = []
    for path in ROOT.rglob("*"):
        if path == ROOT or should_skip(path):
            continue
        if path.is_file() and is_forbidden_path(path):
            path_findings.append(rel(path))
        if path.is_file():
            hits = scan_text(path)
            if hits:
                text_findings.append(f"{rel(path)}: {', '.join(hits)}")

    if path_findings:
        print("Forbidden publish-path candidates:")
        for item in sorted(path_findings):
            print(f"  {item}")
    if text_findings:
        print("Sensitive text candidates:")
        for item in sorted(text_findings):
            print(f"  {item}")
    if path_findings or text_findings:
        return 1
    print("Public repo audit passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
