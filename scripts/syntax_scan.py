#!/usr/bin/env python3
"""Fail on Python, shell, JSON, YAML, and TOML syntax errors and warnings."""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import tempfile
import tomllib
import warnings
from pathlib import Path

import yaml

SKIP_DIRS = {
    ".git",
    "target",
    "build",
    "dist",
    "node_modules",
    ".venv",
    ".venv-sidecar",
    "venv312",
    "gym-pybullet-drones",
    "__pycache__",
}


def selftest() -> int:
    """Require the CLI to reject every malformed input class."""
    cases = {
        "bad.py": "def broken(:\n",
        "bad.sh": "if true; then\n",
        "bad.json": "{\n",
        "bad.yml": "name: Optional: invalid\n",
        "bad.toml": "[broken\n",
        "escape.py": r'value = """\m"""' + "\n",
    }
    with tempfile.TemporaryDirectory(prefix="source-syntax-selftest-") as directory:
        root = Path(directory)
        for name, source in cases.items():
            (root / name).write_text(source, encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--root", str(root)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if result.returncode != 1:
                print(f"selftest: {name} returned {result.returncode}, expected 1", file=sys.stderr)
                return 1
            try:
                payload = json.loads(result.stdout)
            except json.JSONDecodeError:
                print(f"selftest: {name} did not return JSON evidence", file=sys.stderr)
                return 1
            if not payload.get("failures"):
                print(f"selftest: {name} returned no failure evidence", file=sys.stderr)
                return 1
            print(f"selftest: {name} rejected as expected")
    print("selftest: all six malformed cases returned exit 1")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--selftest", action="store_true", help="reject six intentional malformed fixtures")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    root = args.root.resolve()
    warnings.simplefilter("error", SyntaxWarning)
    counts = {"python": 0, "shell": 0, "json": 0, "yaml": 0, "toml": 0}
    failures = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or any(part in SKIP_DIRS for part in path.parts):
            continue
        relative = path.relative_to(root)
        try:
            suffix = path.suffix.lower()
            if suffix == ".py":
                counts["python"] += 1
                ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(relative))
            elif suffix == ".sh":
                counts["shell"] += 1
                result = subprocess.run(
                    ["bash", "-n", relative.as_posix()],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                if result.returncode:
                    raise ValueError(result.stderr.strip())
            elif suffix == ".json":
                counts["json"] += 1
                json.loads(path.read_text(encoding="utf-8-sig"))
            elif suffix in {".yml", ".yaml"}:
                counts["yaml"] += 1
                yaml.safe_load(path.read_text(encoding="utf-8-sig"))
            elif suffix == ".toml":
                counts["toml"] += 1
                with path.open("rb") as handle:
                    tomllib.load(handle)
        except Exception as exc:
            failures.append({"path": relative.as_posix(), "error": str(exc)})
    print(json.dumps({"counts": counts, "failures": failures}, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
