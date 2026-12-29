#!/usr/bin/env python3
"""Baseline repository secret scanner for UbuntuHybridAI PR security gates."""

from __future__ import annotations

import pathlib
import re
import sys

SECRET_PATTERNS = [
    ("AWS Access Key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("GitHub Token", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("Private Key Header", re.compile(r"-----BEGIN (?:OPENSSH|RSA|EC|DSA) PRIVATE KEY-----")),
    ("Google API Key", re.compile(r"AIza[0-9A-Za-z\-_]{35}")),
]

SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "dist", "tests"}


def main() -> int:
    root = pathlib.Path(".").resolve()
    findings: list[str] = []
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
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(text):
                findings.append(f"{path.relative_to(root)}: {label}")

    if findings:
        print("SECRET SCAN FAILED:\n" + "\n".join(findings), file=sys.stderr)
        return 1
    print("Baseline secret scan passed (0 leaked credentials).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
