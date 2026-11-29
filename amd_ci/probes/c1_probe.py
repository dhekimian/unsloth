#!/usr/bin/env python3
"""Probe: carbon0#1a (H3 Vulkan GTT, old vs new sd.cpp pin) + R9-AMD-PE16K (cold MIOpen Find, Qwen3-VL patch embed)
on gfx1151 Linux. Observes only; criteria/c1_measure.py gates and tabulates. Items live in probes/c1/c1_items.py.

Head state only (a --merged job: base = main's parent 0a7.., head = main e11dfebd84, the sd.cpp pin bump). The h3gtt
item installs each pin with its own tree's installer; everything else runs on the head tree (main). Nothing is
judged between states. No token is read or passed.

  python c1_probe.py --state head --checkout <tree> --out obs.json --items smoke,pe16k,h3gtt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "c1"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--items", required = True)
    ap.add_argument("--w", type = int, default = 864)
    ap.add_argument("--h", type = int, default = 480)
    ap.add_argument("--frames", type = int, default = 124)
    ap.add_argument("--steps", type = int, default = 2)
    ap.add_argument("--order", default = "old,new,new,old")
    ap.add_argument("--held-order", default = "new,old")
    ap.add_argument("--free-gib", type = float, default = 20.0)
    ap.add_argument("--budget-min", type = float, default = 330.0)
    ap.add_argument("--run-timeout", type = int, default = 2400)
    ap.add_argument("--held-timeout", type = int, default = 1800)
    a = ap.parse_args()
    out = Path(a.out)
    obs: dict = {"state": a.state, "args": {"items": a.items}}

    def save():
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
        os.replace(tmp, out)

    if a.state != "head":
        obs["skipped"] = "measured on the head state only (the h3gtt item installs both pins itself)"
        save()
        return 0
    head = Path(a.checkout).resolve()
    root = out.resolve().parents[2]  # $AMD_CI_WORK; never inside the uploaded out/
    ctx = {"backend": str(head / "studio" / "backend"), "head_tree": str(head), "base_tree": str(head.parent / "base"),
           "work": out.parent / "c1work", "scratch": root / "c1_scratch", "log": out.parent / "c1_children.log",
           "py": sys.executable, "save": save, "t0": time.time(),
           "h3gtt_args": {"w": a.w, "h": a.h, "frames": a.frames, "steps": a.steps, "order": a.order,
                          "held_order": a.held_order, "free_gib": a.free_gib, "budget_min": a.budget_min,
                          "run_timeout": a.run_timeout, "held_timeout": a.held_timeout}}
    for k in ("work", "scratch"):
        Path(ctx[k]).mkdir(parents = True, exist_ok = True)
    obs["env"] = {"runner": os.environ.get("RUNNER_NAME"), "base_exists": Path(ctx["base_tree"]).is_dir(),
                  "python": sys.version.split()[0]}
    try:
        import c1_items
        items = c1_items.ITEMS
    except Exception:  # noqa: BLE001
        obs["module_error"] = traceback.format_exc()[-1500:]
        save()
        return 0
    names = [x for x in a.items.split(",") if x]
    save()
    for i, item in enumerate(names):
        t = time.time()
        if item == "pe16k" and "h3gtt" in names:
            try:
                c1_items.start_h3_downloads(ctx)  # 33 GB of H3 files download while pe16k runs
            except Exception:  # noqa: BLE001
                obs["h3_download_start_error"] = traceback.format_exc()[-800:]
        if item not in items:
            obs[f"{item}_error"] = f"unknown item (known: {sorted(items)})"
            save()
            continue
        try:
            items[item](ctx, obs)
        except Exception:  # noqa: BLE001
            obs[f"{item}_error"] = traceback.format_exc()[-2500:]
            if i == 0:
                obs.setdefault("item_s", {})[item] = round(time.time() - t, 1)
                save()
                return 0  # the smoke step failed: no large arms
        obs.setdefault("item_s", {})[item] = round(time.time() - t, 1)
        save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
