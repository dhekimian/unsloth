#!/usr/bin/env python3
"""States for the Inkling Vulkan differential: release zips, two of them with a ggml-vulkan.dll built in this run.

  --dll-dir holds base/ggml-vulkan.dll (release pins, no fix) and fix/ggml-vulkan.dll (+ ggml-org #29791).
Order: ref_b12776, base, head, ctl_rebuilt, b12827. Emits the states.json shape differential.py consumes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ARMS = [
    ("ref_b12776", "b12776-mix-ef2df21", ""),
    ("base", "b12858-mix-86f7dbf", ""),
    ("head", "b12858-mix-86f7dbf", "fix"),
    ("ctl_rebuilt", "b12858-mix-86f7dbf", "base"),
    ("b12827", "b12827-mix-034de92", ""),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dll-dir", required = True, type = Path)
    ap.add_argument("--root", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    paths, commits = {}, {}
    for name, rel, dll in ARMS:
        d = (args.root / "states" / name).resolve()
        d.mkdir(parents = True, exist_ok = True)
        vk = ""
        if dll:
            p = (args.dll_dir / dll / "ggml-vulkan.dll").resolve()
            if not p.is_file():
                raise SystemExit(f"missing {p}")
            vk = str(p)
        (d / "release.json").write_text(json.dumps({"release": rel, "vk_dll": vk, "arm": name}), encoding = "utf-8")
        paths[name] = str(d)
        commits[name] = rel + (f"+{dll}dll" if dll else "")
        print(f"{name:12s} {rel} {vk}")
    doc = {"pr": 0, "merged": False, "commits": commits, "paths": paths}
    args.out.parent.mkdir(parents = True, exist_ok = True)
    args.out.write_text(json.dumps(doc, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
