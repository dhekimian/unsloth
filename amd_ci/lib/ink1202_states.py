#!/usr/bin/env python3
"""States for the unsloth#20518 differentials: shipped release bundles plus two source builds from this run.

  --src-dir holds base_src/ and head/, each the build's bin directory (extracted artifact):
    head     = upstream ggml-org b12927 + amd_ci/patches/pinset_b12927_99294e2116.diff (the 47-pin candidate set)
    base_src = upstream ggml-org b12858 + amd_ci/patches/pinset_b12858_71bd331ded.diff (the shipped b12858-mix tree)
  built with the release's own flags, so base vs base_src is an A/A on the toolchain.
A missing source build is still emitted (with "missing"), so the probe records it and the criteria gate fails
instead of the state silently disappearing.
Emits the states.json shape differential.py consumes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ALL_MODELS = ["ink_q3", "ink_q4", "gemma26"]
# (name, release tag or "", source key or "", expected: "defect" | "clean" | "fix" | "ref")
ARMS = {
    ("linux", "vulkan"): [
        ("base", "b12858-mix-86f7dbf", "", "defect"),
        ("head", "", "head", "fix"),
        ("base_src", "", "base_src", "defect"),
        ("ref_b12776", "b12776-mix-ef2df21", "", "clean"),
        ("prev_b12651", "b12651-mix-c7059d6", "", "clean"),
    ],
    ("windows", "vulkan"): [
        ("base", "b12858-mix-86f7dbf", "", "defect"),
        ("head", "", "head", "fix"),
        ("base_src", "", "base_src", "defect"),
        ("ref_b12776", "b12776-mix-ef2df21", "", "clean"),
    ],
    # ROCm (HIP) is a regression check: base = the prebuilt the older unsloth-rocm:studio image's
    # llama.cpp tag (b12651), head = the pin-set build. b12858 release + source build give the A/A.
    ("linux", "rocm"): [
        ("base", "b12651-mix-c7059d6", "", "ref"),
        ("head", "", "head", "fix"),
        ("b12858_rel", "b12858-mix-86f7dbf", "", "ref"),
        ("base_src", "", "base_src", "ref"),
    ],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--os", required = True, choices = ["linux", "windows"])
    ap.add_argument("--backend", required = True, choices = ["vulkan", "rocm"])
    ap.add_argument("--src-dir", required = True, type = Path)
    ap.add_argument("--ld-extra", action = "append", default = [])
    ap.add_argument("--models", default = ",".join(ALL_MODELS))
    ap.add_argument("--root", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    models = [m for m in args.models.split(",") if m]
    paths, commits = {}, {}
    for name, rel, src, expect in ARMS[(args.os, args.backend)]:
        d = (args.root / "states" / args.backend / name).resolve()
        d.mkdir(parents = True, exist_ok = True)
        cfg = {"arm": name, "backend": args.backend, "release": rel, "src": src, "expect": expect,
               "models": models, "ld_extra": args.ld_extra if src else [], "bin_dir": ""}
        if src:
            b = (args.src_dir / src).resolve()
            exe = "llama-bench.exe" if args.os == "windows" else "llama-bench"
            hits = sorted((Path(r) / exe for r, _, fs in os.walk(b, followlinks = True) if exe in fs),
                          key = lambda p: len(p.parts)) if b.is_dir() else []
            if hits:
                cfg["bin_dir"] = str(hits[0].parent)
            else:
                cfg["missing"] = f"no {exe} under {b} (source build failed or its artifact is absent)"
        (d / "release.json").write_text(json.dumps(cfg, indent = 2), encoding = "utf-8")
        paths[name] = str(d)
        commits[name] = rel or {"head": "b12927+pinset@99294e2116", "base_src": "b12858+pinset@71bd331ded"}[src]
        print(f"{name:12s} {commits[name]:28s} {cfg.get('bin_dir') or cfg.get('missing') or ''}")
    doc = {"pr": 0, "merged": False, "commits": commits, "paths": paths}
    args.out.parent.mkdir(parents = True, exist_ok = True)
    args.out.write_text(json.dumps(doc, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
