#!/usr/bin/env python3
"""Check relative Markdown links and images in tracked files."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parents[2]
LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
SKIP_PREFIXES = ("http://", "https://", "mailto:", "tel:", "data:", "#")


def tracked_markdown() -> list[Path]:
    try:
        raw = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others",
                                       "--exclude-standard", "--", "*.md"], cwd=REPO_ROOT)
    except (OSError, subprocess.CalledProcessError):
        return sorted(p for p in REPO_ROOT.rglob("*.md") if ".git" not in p.parts)
    return [REPO_ROOT / p for p in raw.decode().split("\0") if p]


def without_code_blocks(text: str) -> str:
    lines, in_block = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_block = not in_block
            lines.append("")
        elif in_block:
            lines.append("")
        else:
            lines.append(line)
    return "\n".join(lines)


def check_file(path: Path) -> list[str]:
    errors = []
    for line_no, line in enumerate(without_code_blocks(path.read_text(encoding="utf-8")).splitlines(), 1):
        for raw_target in LINK.findall(line):
            target = raw_target.strip().strip("<>")
            if not target or target.startswith(SKIP_PREFIXES):
                continue
            target = unquote(target.split("#", 1)[0].split("?", 1)[0])
            if not target:
                continue
            resolved = REPO_ROOT / target.lstrip("/") if target.startswith("/") else path.parent / target
            if not resolved.exists():
                rel = path.relative_to(REPO_ROOT)
                errors.append(f"{rel}:{line_no}: missing link target: {raw_target}")
    return errors


def main() -> None:
    errors = []
    files = tracked_markdown()
    for path in files:
        errors.extend(check_file(path))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        raise SystemExit(1)
    print(f"checked {len(files)} Markdown files; all relative links resolve")


if __name__ == "__main__":
    main()
