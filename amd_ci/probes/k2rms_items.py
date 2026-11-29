#!/usr/bin/env python3
"""r14b item 3 (r14-neon0#3): Windows gfx1151 Krea-2-Turbo 1024^2, 8 steps, Studio's eager tier (speed_mode=eager, as
#20196 resolves a never-compiling gfx1151 load), main tree (the head state). One fresh process (probes/k2w/win_arm.py):
1 warm-up + 2 timed renders, then one more render whose denoiser call 3 runs under torch.profiler with every
Krea2RMSNorm call in a record_function range (probes/k2w/rms_prof.py), plus an isolated replay of those calls.
Real weights: the public unsloth/Krea-2-Turbo repo, fetched token-free (token=False); no secret is read or passed."""
from __future__ import annotations

import json
from pathlib import Path

from k2w_common import K2W, prefetch, run_py
from k2w_items import GEN, KREA, PATTERNS

LOAD = {"model_kind": "pipeline", "speed_mode": "eager"}
RMS_STEP = 3


def item_rms(ctx, obs):
    obs["krea_prefetch"] = {k: v for k, v in prefetch(ctx, KREA, PATTERNS).items()
                            if k in ("rc", "path", "wall_s", "tail", "missing")}
    ctx["save"]()
    od = Path(ctx["work"]) / "krea"
    od.mkdir(parents = True, exist_ok = True)
    tag = "krea_rms_eager"
    args = ["--root", ctx["backend"], "--kind", "image", "--model", KREA, "--tag", tag, "--out", od,
            "--load", json.dumps(LOAD), "--gen", json.dumps(GEN), "--prompts", "2", "--warmup", "1",
            "--rms-prof", str(RMS_STEP)]
    rec = run_py(ctx, K2W / "win_arm.py", args, od / tag / "record.json", timeout = 3 * 3600, tag = tag)
    for k in ("proc_load", "proc_end", "proc_dropped", "flags_load", "status_multigpu"):
        rec.pop(k, None)
    if isinstance(rec.get("i8_log"), list):
        rec["i8_log"] = rec["i8_log"][-80:]
    rec["tree"] = "head (main)"
    obs["rms"] = rec
    ctx["save"]()


ITEMS = {"rms": item_rms}
