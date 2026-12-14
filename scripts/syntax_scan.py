#!/usr/bin/env python3
"""Fail on Python, shell, JSON, YAML, and TOML syntax errors and warnings."""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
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
