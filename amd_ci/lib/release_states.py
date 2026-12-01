#!/usr/bin/env python3
"""States for a llama.cpp PREBUILT differential: base / head are two unslothai/llama.cpp release
tags (bNNNNN-mix-<pinset>), not code. Each state's checkout is a directory holding release.json,
which the probe reads to fetch that release's asset. Extra rounds (base_r2, head_r2, ...) repeat
the arms in alternating order. Emits the states.json shape differential.py consumes. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-release", required = True)
    ap.add_argument("--head-release", required = True)
    ap.add_argument("--rounds", type = int, default = 2)
    ap.add_argument("--issue", type = int, default = 0)
    ap.add_argument("--root", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    for r in (args.base_release, args.head_release):
        if not re.fullmatch(r"b\d+-mix-[0-9a-f]{7}", r):
            raise SystemExit(f"{r!r}: not a bNNNNN-mix-<sha7> release tag")
    if args.base_release == args.head_release:
        raise SystemExit("base and head are the same release")
    rel = {"base": args.base_release, "head": args.head_release}
    paths = {}
    for i in range(1, args.rounds + 1):
        for arm in ("base", "head"):
            name = arm if i == 1 else f"{arm}_r{i}"
            d = (args.root / "states" / name).resolve()
            d.mkdir(parents = True, exist_ok = True)
            (d / "release.json").write_text(json.dumps({"release": rel[arm], "arm": arm, "round": i}),
                                            encoding = "utf-8")
            paths[name] = str(d)
            print(f"{name:8s} {rel[arm]}  {d}")
    doc = {"pr": args.issue, "merged": False, "commits": rel, "paths": paths}
    args.out.parent.mkdir(parents = True, exist_ok = True)
    args.out.write_text(json.dumps(doc, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
