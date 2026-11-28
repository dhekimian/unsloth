#!/usr/bin/env python3
"""Repeat-launch determinism stress of the RDNA W8A8 int8 GEMM tiles (observes only).

Per shape: today's tile computes the reference once; then every tile (today's included) runs N times on the same
operands into a scratch buffer, each output compared with torch.equal to the reference. A mismatch records the launch
index, the number of differing elements, the max abs difference and the first differing (row, col).

  python stress.py --backend STUDIO_BACKEND --out stress.json [--budget-s 900]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

# (M, N, K, launches per tile)
SHAPES = [(4118, 4096, 4096, 6000), (4118, 12288, 4096, 2000), (4118, 4096, 12288, 2000)]
EXTRA = [(128, 64, 128, 4, 4, 2), (64, 128, 128, 16, 4, 2)]  # tiles the Windows prototype race also picked


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--budget-s", type = float, default = 900)
    a = ap.parse_args()
    out = Path(a.out)
    obs: dict = {"rows": [], "t0": time.time()}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    sys.path.insert(0, str(Path(a.backend).resolve()))
    import torch

    from core.inference import diffusion_native_w8a8_rdna as R
    from core.inference import diffusion_rdna_int8_tile_race as race

    obs["env"] = {"torch": torch.__version__, "platform": sys.platform,
                  "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)}
    dev = torch.device("cuda", 0)
    g = torch.Generator(device = "cpu").manual_seed(1)
    deadline = time.time() + a.budget_s
    per_shape = a.budget_s / len(SHAPES)
    for m, n, k, reps in SHAPES:
        xq = torch.randint(-127, 128, (m, k), generator = g, dtype = torch.int8).to(dev)
        wq = torch.randint(-127, 128, (n, k), generator = g, dtype = torch.int8).to(dev)
        xs = (torch.rand(m, 1, generator = g) * 1e-2 + 1e-4).to(dev)
        ws = (torch.rand(n, generator = g) * 1e-2 + 1e-4).to(dev)
        today = tuple(R._mm_cfg(m, k))
        ref = torch.empty((m, n), device = dev, dtype = torch.bfloat16)
        R._launch_tile(today, xq, xs, wq, ws, None, ref, m, n, k)
        torch.cuda.synchronize()
        scratch = torch.empty_like(ref)
        tiles = [today, *race.RACE_TILES, *[t for t in EXTRA if t not in race.RACE_TILES]]
        shape_end = min(deadline, time.time() + per_shape)
        per_tile = max(1.0, (shape_end - time.time()) / len(tiles))
        for t in tiles:
            row = {"m": m, "n": n, "k": k, "tile": list(t), "today": t == today, "launches": 0, "mismatches": 0,
                   "first": []}
            t_end = time.time() + per_tile
            try:
                for i in range(reps):
                    if time.time() > t_end:
                        break
                    R._launch_tile(t, xq, xs, wq, ws, None, scratch, m, n, k)
                    row["launches"] += 1
                    if not torch.equal(scratch, ref):
                        row["mismatches"] += 1
                        if len(row["first"]) < 5:
                            d = (scratch.float() - ref.float()).abs()
                            nz = (d > 0).nonzero()
                            row["first"].append({"i": i, "n_diff": int((d > 0).sum()), "max": float(d.max()),
                                                 "at": nz[0].tolist() if len(nz) else None})
            except Exception as exc:  # noqa: BLE001
                row["error"] = repr(exc)[:300]
            obs["rows"].append(row)
            save()
        del xq, wq, xs, ws, ref, scratch
        torch.cuda.empty_cache()
    obs["seconds"] = round(time.time() - obs["t0"], 1)
    obs["ok"] = bool(obs["rows"])
    save()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        print(traceback.format_exc(), flush = True)
        sys.exit(1)
