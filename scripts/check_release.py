#!/usr/bin/env python3
"""
Checks before a hand-in: leftover notes in the files, agreement of report and README with the
result files, and typed results in the code.

    python scripts/check_release.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from recompute_claims import check_documents  # noqa: E402
from scripts.audit_hardcoded_results import audit_repository  # noqa: E402

LEFTOVERS = ("TODO(author)", "BUG-", "[[CITE:", "/Users/", "/Library/TeX")
FOLDERS = ("src", "scripts", "tests", "docs", "dashboard", "configs", "report_work")
SUFFIXES = {".py", ".md", ".yaml", ".yml", ".html", ".js", ".json", ".csv", ".tex", ".txt"}
# Files that name the tokens on purpose.
EXCEPTIONS = {
    "scripts/check_release.py", "recompute_claims.py", "report_work/doc_builder.py", "report_work/build_final_report.py", "report_work/build_interim_report.py",
    "report_work/report_sections_method.py", "report_work/report_sections_results.py",
}


def find_leftovers() -> list[str]:
    """Return 'file:line: token' for every leftover token."""
    files = [p for folder in FOLDERS for p in (ROOT / folder).rglob("*") if p.suffix in SUFFIXES]
    files += [p for p in ROOT.iterdir() if p.is_file() and p.suffix in SUFFIXES]
    found = []
    for path in files:
        name = path.relative_to(ROOT).as_posix()
        if name in EXCEPTIONS:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            found += [f"{name}:{number}: {token}" for token in LEFTOVERS if token in line]
    return found


def main() -> int:
    failed = False
    for title, errors in [
        ("Leftover notes and local paths", find_leftovers()),
        ("Report and README against docs/report_values.csv", check_documents()),
        ("Typed results in the code", [] if audit_repository() else ["see docs/hardcode_audit.csv"]),
    ]:
        print(f"{'FAILED' if errors else 'ok':<7} {title}")
        for error in errors[:20]:
            print(f"        {error}")
        failed |= bool(errors)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
