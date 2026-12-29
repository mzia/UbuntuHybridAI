#!/usr/bin/env python3
"""Baseline repository credential pattern scanner for UbuntuHybridAI PR gates."""

from __future__ import annotations

import pathlib
import re
import sys

_CREDENTIAL_RULES = [
    ("AWS Access Key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("GitHub Token", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("Private Key Header", re.compile(r"-----BEGIN (?:OPENSSH|RSA|EC|DSA) PRIVATE KEY-----")),
    ("Google API Key", re.compile(r"AIza[0-9A-Za-z\-_]{35}")),
]

SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "dist", "tests"}


def main() -> int:
    root = pathlib.Path(".").resolve()
    flagged_count = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = set(path.relative_to(root).parts)
        if rel_parts & SKIP_DIRS:
            continue
        if path.name == "secret_scan.py":
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for rule_name, pattern in _CREDENTIAL_RULES:
            if pattern.search(text):
                flagged_count += 1
                print(f"Flagged {rule_name} in {path.relative_to(root)}", file=sys.stderr)

    if flagged_count > 0:
        print(f"Credential scan failed: {flagged_count} potential issue(s) found.", file=sys.stderr)
        return 1
    print("Baseline credential scan passed (0 issues).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
