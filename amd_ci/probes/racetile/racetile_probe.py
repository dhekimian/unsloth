#!/usr/bin/env python3
"""r14b item 1: is the spilling RACE_TILES entry (128,128,128, GROUP_M 4, 4 warps, 2 stages) ever worth racing?

Studio's own RDNA W8A8 Triton GEMM launcher (``diffusion_native_w8a8_rdna._launch_tile``, unchanged source) on the
INT8 GEMM shapes Studio races (Qwen-Image-2.1 from the race-store keys of earlier gfx1151 runs; MiniMax-H3-Image and
FLUX.3 klein from the safetensors headers of the released checkpoints), M = 4096 (1024^2) and 1024 (512^2).
Per shape, observes only:

* exactness of every arm against today's tile with the race's own ``_validate`` (bit view, scratch pre-filled with
  ~ref), aligned M and a partial last M tile (M + 77);
* ABBA-interleaved CUDA-event timing of today's tile, every RACE_TILES entry, the non-spilling 128x128x128 variants
  (8 warps / 1 stage / both) and an A/A duplicate of today's tile;
* N calls of the race's own ``_race`` with RACE_TILES as shipped and N with the spilling tile removed: the pick and
  the wall seconds of each race;
* ISA (VGPRs, spills, scratch) of every compiled tile.

JSON to --out, never stdout."""
from __future__ import annotations

import argparse
import os
import statistics as st
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bigtile_probe import bits, env_info, isa, write  # noqa: E402

# (name, M, K, N)
_BASE = [
    # Qwen-Image-2.1 (hidden 4096; race keys 12288x4096, 4096x4096, 24576x4096, 4096x12288)
    ("q21_qkv", 4096, 12288), ("q21_o", 4096, 4096), ("q21_mlpin", 4096, 24576), ("q21_mlpout", 12288, 4096),
    # MiniMax-H3-Image (hidden 5376, attn 7168): qkv_proj 21504x5376, out_proj 5376x7168, fc1 28672x5376, fc2 5376x14336
    ("h3i_qkv", 5376, 21504), ("h3i_o", 7168, 5376), ("h3i_fc1", 5376, 28672), ("h3i_fc2", 14336, 5376),
    # FLUX.3 klein (hidden 3072): q/k/v/attn_out 3072x3072, fused qkv 9216x3072, mlp_in 18432x3072, mlp_out 3072x9216
    ("f3k_qkvo", 3072, 3072), ("f3k_qkv3", 3072, 9216), ("f3k_mlpin", 3072, 18432), ("f3k_mlpout", 9216, 3072),
]
SHAPES = [(f"{nm}_{m}", m, k, n) for m in (4096, 1024) for nm, k, n in _BASE]
SPILL = (128, 128, 128, 4, 4, 2)
VARIANTS = [
    ("v_128x128x128x4x8x2", (128, 128, 128, 4, 8, 2)),
    ("v_128x128x128x4x4x1", (128, 128, 128, 4, 4, 1)),
    ("v_128x128x128x4x8x1", (128, 128, 128, 4, 8, 1)),
]
PARTIAL_EXTRA = 77


def tname(t):
    return "x".join(map(str, t))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--isa-dir", default = None)
    ap.add_argument("--rounds", type = int, default = 15)
    ap.add_argument("--target-ms", type = float, default = 30.0)
    ap.add_argument("--races", type = int, default = 6)
    ap.add_argument("--shapes", default = "")
    a = ap.parse_args()
    sys.path.insert(0, a.backend)
    obs = {"rows": [], "isa": {}, "compile_errors": {}, "shapes": SHAPES, "spill_tile": list(SPILL),
           "variants": {nm: list(t) for nm, t in VARIANTS}}
    t0 = time.time()
    try:
        import torch

        from core.inference import diffusion_native_w8a8_rdna as R
        from core.inference import diffusion_rdna_int8_tile_race as race
        obs["env"] = env_info(torch)
        obs["studio_cfg"] = {k: list(v) for k, v in R._CFG.items()}
        obs["race_tiles"] = [list(t) for t in race.RACE_TILES]
        obs["race_margin"] = race._RACE_MARGIN
        obs["race_rounds_reps"] = [race._ROUNDS, race._REPS]
        obs["files"] = {"rdna": R.__file__, "race": race.__file__}
        shipped = tuple(race.RACE_TILES)
        no_spill = tuple(t for t in shipped if t != SPILL)
        kern = R._kernels()
        if kern is None:
            raise RuntimeError("Studio's RDNA Triton kernels did not build (R._kernels() is None)")
        if a.isa_dir:
            os.makedirs(a.isa_dir, exist_ok = True)
        launch = R._launch_tile  # Studio's own launcher: (cfg, xq, xs, wq, ws, bias, out, m, n, k)

        def compiled(cfg, xq, xs, wq, ws, out, m, n, k):
            """The same launch as _launch_tile (bias None), returning the CompiledKernel for the ISA read."""
            bm, bn, bk, gm, warps, stages = cfg
            with torch.cuda.device(xq.device):
                return kern.w8a8_mm[(kern.triton.cdiv(m, bm) * kern.triton.cdiv(n, bn),)](
                    xq, wq, xs, ws, ws, out, m, n, k, HAS_BIAS = False, EVEN_K = k % bk == 0, BLOCK_M = bm,
                    BLOCK_N = bn, BLOCK_K = bk, GROUP_M = gm, num_warps = warps, num_stages = stages,
                    enable_fp_fusion = False)

        shapes = [s for s in SHAPES if not a.shapes or s[0] in a.shapes.split(",")]
        for name, m, k, n in shapes:
            ts = time.time()
            g = torch.Generator(device = "cuda").manual_seed(m * 7 + k * 3 + n)
            mp = m + PARTIAL_EXTRA
            xq_all = torch.randint(-127, 128, (mp, k), generator = g, device = "cuda", dtype = torch.int8)
            wq = torch.randint(-127, 128, (n, k), generator = g, device = "cuda", dtype = torch.int8)
            xs_all = torch.rand(mp, generator = g, device = "cuda") * 1e-3 + 1e-4
            ws = torch.rand(n, generator = g, device = "cuda") * 1e-3 + 1e-4
            xq, xs = xq_all[:m].contiguous(), xs_all[:m].contiguous()
            today = tuple(R._mm_cfg(m, k))
            arms = [("today", today)]
            for t in shipped:
                if t != today:
                    arms.append(("race_" + tname(t), t))
            for nm, t in VARIANTS:
                if t != today and t not in shipped:
                    arms.append((nm, t))
            row = {"shape": name, "m": m, "k": k, "n": n, "today": list(today),
                   "cfgs": {nm: list(c) for nm, c in arms}, "exact": {}, "exact_partial": {}, "errors": {}}
            ref = torch.empty((m, n), device = "cuda", dtype = torch.bfloat16)
            launch(today, xq, xs, wq, ws, None, ref, m, n, k)
            ref_p = torch.empty((mp, n), device = "cuda", dtype = torch.bfloat16)
            launch(today, xq_all, xs_all, wq, ws, None, ref_p, mp, n, k)
            torch.cuda.synchronize()
            fns = {}
            for nm, cfg in arms:
                key = f"{tname(cfg)}|evenk{int(k % cfg[2] == 0)}"
                o = torch.empty_like(ref)
                try:
                    if key not in obs["isa"]:
                        ck = compiled(cfg, xq, xs, wq, ws, o, m, n, k)
                        torch.cuda.synchronize()
                        try:
                            obs["isa"][key] = isa(ck, os.path.join(a.isa_dir, key.replace("|", "_") + ".s")
                                                  if a.isa_dir else None)
                        except Exception as exc:  # noqa: BLE001
                            obs["isa"][key] = {"error": repr(exc)[:300]}
                    row["exact"][nm] = bool(race._validate(torch, launch, cfg, ref, o, xq, xs, wq, ws, None, m, n, k))
                    op = torch.empty_like(ref_p)
                    row["exact_partial"][nm] = bool(race._validate(torch, launch, cfg, ref_p, op, xq_all, xs_all, wq,
                                                                   ws, None, mp, n, k))
                    del op
                except Exception as exc:  # noqa: BLE001
                    row["errors"][nm] = f"{type(exc).__name__}: {str(exc)[:400]}"
                    obs["compile_errors"].setdefault(key, row["errors"][nm])
                    continue
                fns[nm] = (lambda cfg = cfg, o = o: launch(cfg, xq, xs, wq, ws, None, o, m, n, k))
            fns["today_aa"] = fns["today"]
            names = list(fns)
            for f in fns.values():
                f()
            torch.cuda.synchronize()

            def round_ms(f, calls):
                e0, e1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                e0.record()
                for _ in range(calls):
                    f()
                e1.record()
                e1.synchronize()
                return e0.elapsed_time(e1) / calls

            est = round_ms(fns["today"], 3)
            calls = int(max(3, min(100, a.target_ms / max(est, 1e-3))))
            ms = {nm: [] for nm in names}
            for r in range(a.rounds):
                for nm in (names if r % 2 == 0 else names[::-1]):
                    ms[nm].append(round_ms(fns[nm], calls))
            row["calls_per_round"] = calls
            row["ms"] = ms
            row["med_ms"] = {nm: st.median(v) for nm, v in ms.items()}
            # the race itself, as shipped and with the spilling tile removed (alternating, same operands)
            races = {"shipped": [], "no_spill": []}
            out = torch.empty_like(ref)
            for i in range(a.races):
                for label, tiles in (("shipped", shipped), ("no_spill", no_spill)) if i % 2 == 0 else (
                        ("no_spill", no_spill), ("shipped", shipped)):
                    race.RACE_TILES = tiles
                    try:
                        torch.cuda.synchronize()
                        tr = time.perf_counter()
                        win, rec = race._race(torch, launch, today, xq, xs, wq, ws, None, out, m, n, k)
                        torch.cuda.synchronize()
                        races[label].append({"pick": None if win is None else list(win), "ms": rec.get("ms"),
                                             "equal": rec.get("equal"), "errors": rec.get("errors"),
                                             "wall_s": round(time.perf_counter() - tr, 4)})
                    except Exception as exc:  # noqa: BLE001
                        races[label].append({"error": f"{type(exc).__name__}: {str(exc)[:300]}"})
                    finally:
                        race.RACE_TILES = shipped
            row["races"] = races
            row["seconds"] = round(time.time() - ts, 1)
            obs["rows"].append(row)
            write(a.out, obs)
            del xq_all, wq, xq, fns, ref, ref_p, out
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        obs["error"] = traceback.format_exc()[-3000:]
    obs["seconds"] = round(time.time() - t0, 1)
    write(a.out, obs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
