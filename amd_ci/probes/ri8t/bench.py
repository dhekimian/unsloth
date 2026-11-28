#!/usr/bin/env python3
"""Per-shape microbench of the RDNA W8A8 int8 GEMM on this GPU (observes only).

Arms, all on the same operands per shape, timed interleaved with CUDA events (median of rounds):
  today    the tree's ``diffusion_native_w8a8_rdna._launch_mm`` (the tile Studio ships for that shape)
  tile:*   the same Triton kernel (``_kernels().w8a8_mm``) at a swept tile (BM, BN, BK, GROUP_M, warps, stages)
  kitchen  comfy-kitchen #338 ``_C.int8_gemm`` (HIP, gfx1151 dual-M), when --kitchen names a built package root
Every arm's bf16 output is compared with torch.equal against today's; an fp64 oracle (int64-exact accumulation, the
same fp32 epilogue order) checks today's output once per shape.

  python bench.py --backend STUDIO_BACKEND --out bench.json [--kitchen ROOT] [--budget-s 1500]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
import traceback
from pathlib import Path

# (family, M, N, K): Qwen-Image-2.1 1024^2 (4096 image + 22 text rows; fused QKV 3x4096, out 4096, fused gate+value
# 2x12288, down 12288 -> 4096) and FLUX.3 klein 1024^2 (4096 / 4176 rows, K 3072 / 9216)
SHAPES = [
    ("q21", 4118, 12288, 4096),
    ("q21", 4118, 4096, 4096),
    ("q21", 4118, 24576, 4096),
    ("q21", 4118, 4096, 12288),
    ("klein", 4176, 3072, 3072),
    ("klein", 4176, 18432, 3072),
    ("klein", 4176, 3072, 9216),
    ("klein", 4096, 18432, 3072),
]


def sweep_tiles():
    out = []
    for bm in (64, 128, 256):
        for bn in (64, 128, 256):
            for bk in (64, 128):
                for w in (4, 8, 16):
                    for s in (1, 2, 3):
                        per_thread = bm * bn / (32 * w)
                        if per_thread < 32 or per_thread > 256:
                            continue
                        lds = (bm + bn) * bk * max(1, s - 1)
                        if lds > 65536:
                            continue
                        if s == 3 and bk == 128:
                            continue
                        out.append((bm, bn, bk, 8, w, s))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--kitchen", default = "")
    ap.add_argument("--budget-s", type = float, default = 1500)
    ap.add_argument("--rounds", type = int, default = 3)
    ap.add_argument("--reps", type = int, default = 5)
    a = ap.parse_args()
    out = Path(a.out)
    obs: dict = {"rows": [], "errors": [], "t0": time.time()}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    sys.path.insert(0, str(Path(a.backend).resolve()))
    import torch
    import triton

    from core.inference import diffusion_native_w8a8_rdna as R

    obs["env"] = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None), "triton": triton.__version__,
                  "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None),
                  "module": R.__file__, "platform": sys.platform}
    kern = R._kernels()
    obs["prepare"] = R.prepare(torch.device("cuda", 0))
    KH = None
    if a.kitchen:
        try:
            sys.path.insert(0, a.kitchen)
            from comfy_kitchen.backends import hip as KH  # noqa: N812
            obs["kitchen_wmma"] = bool(KH.has_wmma())
        except Exception as exc:  # noqa: BLE001
            obs["kitchen_error"] = repr(exc)[:300]
            KH = None
    dev = torch.device("cuda", 0)

    def tile_fn(cfg, xq, xs, wq, ws, out_, m, n, k):
        bm, bn, bk, gm, w, s = cfg

        def f():
            kern.w8a8_mm[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](
                xq, wq, xs, ws, ws, out_, m, n, k, HAS_BIAS = False, EVEN_K = k % bk == 0, BLOCK_M = bm,
                BLOCK_N = bn, BLOCK_K = bk, GROUP_M = gm, num_warps = w, num_stages = s, enable_fp_fusion = False)
        return f

    def kit_fn(xq, xs, wq, ws, out_, m, n, k):
        codes = getattr(KH, "DTYPE_TO_CODE", None)
        if codes is None:
            from comfy_kitchen.backends.eager.quantization import DTYPE_TO_CODE as codes
        w = KH._aligned(wq)
        xs1, ws1 = xs.reshape(-1).float().contiguous(), ws.reshape(-1).float().contiguous()

        def f():
            KH._C.int8_gemm(KH._dl(xq), KH._dl(w), KH._dl(out_), KH._dl(xs1), KH._dl(ws1), 1, None, m, n, k,
                            codes[out_.dtype], KH._stream(xq))
        return f

    def timed(fn, reps):
        ts = []
        for _ in range(reps):
            e0, e1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
            e0.record()
            fn()
            e1.record()
            e1.synchronize()
            ts.append(e0.elapsed_time(e1))
        return st.median(ts)

    def race(fns: dict, rounds: int, reps: int) -> dict:
        for f in fns.values():
            f()
        torch.cuda.synchronize()
        ms = {k: [] for k in fns}
        names = list(fns)
        for r in range(rounds):
            order = names if r % 2 == 0 else names[::-1]
            for nm in order:
                ms[nm].append(timed(fns[nm], reps))
        return {k: round(st.median(v), 4) for k, v in ms.items()}

    tiles = sweep_tiles()
    obs["tiles"] = tiles
    deadline = time.time() + a.budget_s
    g = torch.Generator(device = "cpu").manual_seed(0)
    for fam, m, n, k in SHAPES:
        if time.time() > deadline:
            obs["errors"].append(f"budget hit before {fam} {m}x{n}x{k}")
            break
        row: dict = {"family": fam, "m": m, "n": n, "k": k, "today_cfg": list(R._mm_cfg(m, k))}
        t_shape = time.time()
        xq = torch.randint(-127, 128, (m, k), generator = g, dtype = torch.int8).to(dev)
        wq = torch.randint(-127, 128, (n, k), generator = g, dtype = torch.int8).to(dev)
        xs = (torch.rand(m, 1, generator = g) * 1e-2 + 1e-4).to(dev)
        ws = (torch.rand(n, generator = g) * 1e-2 + 1e-4).to(dev)
        o_today = torch.empty((m, n), device = dev, dtype = torch.bfloat16)
        R._launch_mm(xq, xs, wq, ws, None, o_today, m, n, k)
        torch.cuda.synchronize()
        # fp64 oracle: exact integer products summed in float64 (exact below 2**53), then the kernel's fp32 epilogue
        rs = slice(0, min(m, 512))
        acc = (xq[rs].double() @ wq.double().t()).float()
        ref = ((acc * xs[rs]) * ws.reshape(1, -1)).to(torch.bfloat16)
        row["today_vs_oracle_equal"] = bool(torch.equal(ref, o_today[rs]))
        del acc, ref
        fns = {"today": lambda: R._launch_mm(xq, xs, wq, ws, None, o_today, m, n, k)}
        scratch = torch.empty_like(o_today)
        eq = {}
        compiled, failed = 0, []
        for cfg in tiles:
            f = tile_fn(cfg, xq, xs, wq, ws, scratch, m, n, k)
            try:
                scratch.zero_()
                f()
                torch.cuda.synchronize()
            except Exception as exc:  # noqa: BLE001 - a tile that does not build here
                failed.append([list(cfg), repr(exc)[:160]])
                continue
            compiled += 1
            name = "tile:" + "x".join(map(str, cfg))
            eq[name] = bool(torch.equal(scratch, o_today))
            fns[name] = f
        if KH is not None:
            try:
                f = kit_fn(xq, xs, wq, ws, scratch, m, n, k)
                scratch.zero_()
                f()
                torch.cuda.synchronize()
                eq["kitchen"], fns["kitchen"] = bool(torch.equal(scratch, o_today)), f
            except Exception as exc:  # noqa: BLE001
                row["kitchen_error"] = repr(exc)[:300]
        row["equal"] = eq
        row["failed"] = failed
        # screen every arm once (1 round x 3 reps), then race the top 6 + today + kitchen interleaved
        screen = {}
        for nm, f in fns.items():
            try:
                f()
                torch.cuda.synchronize()
                screen[nm] = round(timed(f, 3), 4)
            except Exception as exc:  # noqa: BLE001
                row.setdefault("time_errors", []).append([nm, repr(exc)[:160]])
        row["screen_ms"] = screen
        cands = sorted((nm for nm in screen if nm.startswith("tile:")), key = lambda x: screen[x])[:6]
        finals = {nm: fns[nm] for nm in ["today", *cands, *(["kitchen"] if "kitchen" in fns else [])]}
        # GROUP_M variants of the best two tiles
        for nm in cands[:2]:
            cfg = tuple(int(v) for v in nm.split(":")[1].split("x"))
            for gm in (2, 4, 16):
                c2 = (cfg[0], cfg[1], cfg[2], gm, cfg[4], cfg[5])
                f = tile_fn(c2, xq, xs, wq, ws, scratch, m, n, k)
                try:
                    scratch.zero_()
                    f()
                    torch.cuda.synchronize()
                except Exception:  # noqa: BLE001
                    continue
                n2 = "tile:" + "x".join(map(str, c2))
                row["equal"][n2] = bool(torch.equal(scratch, o_today))
                finals[n2] = f
        row["final_ms"] = race(finals, a.rounds, a.reps)
        best = min((nm for nm in row["final_ms"] if nm.startswith("tile:") and row["equal"].get(nm)),
                   key = lambda x: row["final_ms"][x], default = None)
        row["best_tile"] = best
        row["best_ms"] = row["final_ms"].get(best) if best else None
        row["today_ms"] = row["final_ms"]["today"]
        row["kitchen_ms"] = row["final_ms"].get("kitchen")
        row["tops"] = {nm: round(2 * m * n * k / (v * 1e-3) / 1e12, 2) for nm, v in row["final_ms"].items() if v}
        row["compiled"], row["seconds"] = compiled, round(time.time() - t_shape, 1)
        obs["rows"].append(row)
        save()
        del xq, wq, xs, ws, o_today, scratch, fns, finals
        torch.cuda.empty_cache()
    obs["seconds"] = round(time.time() - obs["t0"], 1)
    obs["ok"] = len(obs["rows"]) == len(SHAPES)
    save()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        print(traceback.format_exc(), flush = True)
        sys.exit(1)
