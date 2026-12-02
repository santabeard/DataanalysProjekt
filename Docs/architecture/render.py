#!/usr/bin/env python3
"""Render the architecture SVGs and embed a hash of the source .dot file.

    python3 Docs/architecture/render.py          # render both diagrams
    python3 Docs/architecture/render.py --check  # verify the SVGs are up to date
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
NAMES = ["repo-overview", "repo-dependencies"]
MARKER = re.compile(r"<!-- architecture-source-sha256: [0-9a-f]{64} -->\n?")
MARKER_PREFIX = "<!-- architecture-source-sha256: "


def _rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


def source_hash(dot: Path) -> str:
    return hashlib.sha256(dot.read_bytes()).hexdigest()


def _marker(dot: Path) -> str:
    return f"{MARKER_PREFIX}{source_hash(dot)} -->"


def _render(name: str) -> None:
    dot = HERE / f"{name}.dot"
    svg = HERE / f"{name}.svg"
    if shutil.which("dot") is None:
        raise SystemExit("error: Graphviz 'dot' is not on PATH")
    run = subprocess.run(["dot", "-Tsvg", str(dot)], capture_output=True, text=True)
    if run.returncode:
        sys.stderr.write(run.stderr)
        raise SystemExit(f"error: Graphviz failed for {_rel(dot)}")
    text = MARKER.sub("", run.stdout)
    lines = text.splitlines(keepends=True)
    insert_at = 1 if lines and lines[0].startswith("<?xml") else 0
    lines.insert(insert_at, _marker(dot) + "\n")
    svg.write_text("".join(lines), encoding="utf-8")
    print(f"wrote {_rel(svg)}")


def _check(name: str) -> bool:
    dot = HERE / f"{name}.dot"
    svg = HERE / f"{name}.svg"
    if not svg.exists():
        print(f"{_rel(svg)}: missing; run python3 Docs/architecture/render.py", file=sys.stderr)
        return False
    match = MARKER.search(svg.read_text(encoding="utf-8"))
    expected = _marker(dot)
    if not match or match.group(0).strip() != expected:
        print(f"{_rel(svg)}: stale; run python3 Docs/architecture/render.py", file=sys.stderr)
        return False
    if shutil.which("dot") is None:
        print("warning: Graphviz 'dot' is not on PATH; skipped .dot syntax check", file=sys.stderr)
        return True
    run = subprocess.run(["dot", "-Tsvg", str(dot)], capture_output=True, text=True)
    if run.returncode:
        sys.stderr.write(run.stderr)
        print(f"{_rel(dot)}: Graphviz syntax check failed", file=sys.stderr)
        return False
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="verify hashes and .dot syntax without writing")
    args = parser.parse_args(argv)
    if args.check:
        ok = all([_check(name) for name in NAMES])
        if not ok:
            raise SystemExit(1)
        print("architecture diagrams are up to date")
    else:
        for name in NAMES:
            _render(name)


if __name__ == "__main__":
    main()
