#!/usr/bin/env python3
"""Two consecutive MOSS-Image renders at Studio's Auto load, nothing patched (fresh process per arm).

  two_renders.py --backend <tree>/studio/backend --out-dir D [--steps 12] [--size 1024]

Loads OpenMOSS-Team/MOSS-Image-SFT through DiffusionBackend with no load kwargs (the UI's Auto; the bf16 row fetches
from public unsloth/MOSS-Image-SFT-FP8), then renders two different prompts back to back, as a user would.
Per render: ok / error + traceback tail, wall s, md5 of the pixels, PNG (lossless). Also records which tree the
weight-pitch module came from and its counters. Observes only; JSON to D/record.json."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

PROMPTS = [
    "a red fox sitting in fresh snow at golden hour, detailed fur, shallow depth of field",
    "a cluttered watchmaker's workbench under a desk lamp, brass gears, tweezers, a loupe, macro photo",
]
SEED = 20261201


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required = True)
    ap.add_argument("--out-dir", required = True)
    ap.add_argument("--steps", type = int, default = 12)
    ap.add_argument("--size", type = int, default = 1024)
    a = ap.parse_args()
    for k in [k for k in os.environ if "TOKEN" in k]:
        os.environ.pop(k, None)
    out = Path(a.out_dir)
    out.mkdir(parents = True, exist_ok = True)
    sys.path.insert(0, os.path.abspath(a.backend))
    rec: dict = {"args": vars(a), "renders": [],
                 "env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_DIFFUSION_ROCM")}}

    def save():
        (out / "record.json").write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")
    try:
        import numpy as np
        import torch

        rec["torch"], rec["hip"] = torch.__version__, torch.version.hip
        rec["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
        from core.inference import diffusion_rocm_weight_pitch as wp
        from core.inference.diffusion import DiffusionBackend

        rec["weight_pitch_file"] = wp.__file__
        rec["has_child_hooks"] = hasattr(wp, "_CHILD_HOOKS_ATTR")
        eng = DiffusionBackend()
        t0 = time.perf_counter()
        eng.begin_load("OpenMOSS-Team/MOSS-Image-SFT")
        deadline = time.time() + 5400
        while True:
            p = eng.load_progress() or {}
            if p.get("phase") == "ready":
                break
            if p.get("phase") == "error" or p.get("error"):
                raise RuntimeError(f"load failed: {p.get('error')}")
            if time.time() > deadline:
                raise TimeoutError(str(p))
            time.sleep(0.5)
        rec["load_s"] = round(time.perf_counter() - t0, 1)
        st = eng.status() or {}
        rec["status"] = {k: st.get(k) for k in ("speed_mode", "speed_optims", "transformer_quant",
                                                 "text_encoder_quant", "dtype")}
        save()
        for r, prompt in enumerate(PROMPTS):
            row: dict = {"r": r}
            t = time.perf_counter()
            try:
                res = eng.generate(prompt = prompt, seed = SEED, width = a.size, height = a.size, steps = a.steps,
                                   guidance = 2.5)
                torch.cuda.synchronize()
                arr = np.asarray(res["images"][0].convert("RGB"), dtype = np.uint8)
                row.update(ok = True, md5 = hashlib.md5(arr.tobytes()).hexdigest())
                res["images"][0].convert("RGB").save(out / f"r{r}.png")
            except Exception as exc:  # noqa: BLE001
                row.update(ok = False, error = repr(exc)[:600], tb = traceback.format_exc()[-1200:])
            row["wall_s"] = round(time.perf_counter() - t, 2)
            row["pitch_stats"] = dict(wp.STATS)
            rec["renders"].append(row)
            print("RENDER", json.dumps({k: v for k, v in row.items() if k != "tb"}), flush = True)
            save()
    except BaseException as exc:  # noqa: BLE001
        rec["error"] = repr(exc)[:600]
        rec["tb"] = traceback.format_exc()[-3000:]
    save()
    print("DONE", json.dumps({k: rec.get(k) for k in ("status", "error")}, default = str), flush = True)
    os._exit(0)


if __name__ == "__main__":
    main()
