#!/usr/bin/env python3
"""r14-neon0#1 step 1: Studio's RDNA W8A8 Triton GEMM (``diffusion_native_w8a8_rdna.w8a8_mm``, unchanged source)
launched at the comfy-kitchen #338 shape (256x128x128, dual-M = 2 x 128-row tiles sharing one B tile, single LDS
buffer) and contrast arms, against today's tile and every ``RACE_TILES`` candidate. Observes only:

* ISA per compiled variant: ds_load_b128 / b64 / b32 / u8 counts, LDS bytes, VGPRs, scratch / spills (AMDGCN saved).
* bit equality (int16 view of the bf16 output, scratch pre-filled with ~ref) vs today's tile, aligned and partial M.
* ABBA-interleaved timing (median per arm over rounds; an A/A duplicate of today's tile for noise).

JSON to --out, never stdout."""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics as st
import sys
import time
import traceback

# (name, M, K, N): Qwen-Image-2.1 1024^2 (4096 image rows; hidden 3072; qkv / fused 9216; mlp 12288; mlp down),
# and 512^2 (1024 rows)
SHAPES = [
    ("q21_o_4096", 4096, 3072, 3072),
    ("q21_qkv_4096", 4096, 3072, 9216),
    ("q21_up_4096", 4096, 3072, 12288),
    ("q21_down_4096", 4096, 12288, 3072),
    ("q21_o_1024", 1024, 3072, 3072),
    ("q21_qkv_1024", 1024, 3072, 9216),
    ("q21_up_1024", 1024, 3072, 12288),
    ("q21_down_1024", 1024, 12288, 3072),
]
PARTIAL_EXTRA = 77  # rows past the shape: a partial last M tile for the exactness check

# (name, (BM, BN, BK, GROUP_M, warps, stages), extra launch options)
BIG_ARMS = [
    ("big_w8_s1", (256, 128, 128, 2, 8, 1), {}),
    ("big_w16_s1", (256, 128, 128, 2, 16, 1), {}),
    ("big_w16_s1_g4", (256, 128, 128, 4, 16, 1), {}),
    ("big_w16_s1_g8", (256, 128, 128, 8, 16, 1), {}),
    ("big_w16_s1_wpe1", (256, 128, 128, 2, 16, 1), {"waves_per_eu": 1}),
    ("big_w16_s1_wpe2", (256, 128, 128, 2, 16, 1), {"waves_per_eu": 2}),
    ("big_w8_s1_wpe2", (256, 128, 128, 2, 8, 1), {"waves_per_eu": 2}),
    ("big_w16_s1_nonk16", (256, 128, 128, 2, 16, 1), {"matrix_instr_nonkdim": 16}),
    ("big_w16_s1_lpf", (256, 128, 128, 2, 16, 1), {"schedule_hint": "local-prefetch"}),
    ("big_w8_s2", (256, 128, 128, 2, 8, 2), {}),
    ("big_w16_s2", (256, 128, 128, 2, 16, 2), {}),
    ("big_bk64_w16_s2", (256, 128, 64, 2, 16, 2), {}),
    ("big_bk64_w8_s2", (256, 128, 64, 2, 8, 2), {}),
    ("dualn_w16_s1", (128, 256, 128, 2, 16, 1), {}),
]


def write(path, obj):
    with open(path, "w", encoding = "utf-8") as fh:
        fh.write(json.dumps(obj, default = str, indent = 1))


def env_info(torch):
    info = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None)}
    try:
        import triton
        info["triton"] = triton.__version__
    except Exception as exc:  # noqa: BLE001
        info["triton_error"] = repr(exc)
    try:
        p = torch.cuda.get_device_properties(0)
        info["arch"] = getattr(p, "gcnArchName", None)
        info["name"] = p.name
        info["total_gib"] = round(p.total_memory / 2**30, 1)
    except Exception as exc:  # noqa: BLE001
        info["arch_error"] = repr(exc)
    return info


def isa(ck, save_path = None):
    asm = getattr(ck, "asm", {}) or {}
    gcn = asm.get("amdgcn") or ""
    if isinstance(gcn, bytes):
        gcn = gcn.decode(errors = "replace")
    out = {"has_amdgcn": bool(gcn)}
    if gcn:
        if save_path:
            with open(save_path, "w", encoding = "utf-8") as fh:
                fh.write(gcn)
        for m in ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count", "private_segment_fixed_size",
                  "group_segment_fixed_size", "wavefront_size"):
            x = re.search(rf"\.{m}:\s+(\d+)", gcn)
            out[m] = int(x.group(1)) if x else None
        for m in ("ScratchSize", "NumVgprs", "Occupancy", "LDSByteSize"):
            x = re.search(rf";\s*{m}:\s*(\d+)", gcn)
            out[m] = int(x.group(1)) if x else None
        ops = re.findall(r"^\s+(ds_[a-z0-9_]+|scratch_[a-z0-9_]+|v_wmma_[a-z0-9_]+|global_load_[a-z0-9_]+|"
                         r"buffer_load_[a-z0-9_]+|s_barrier)\b", gcn, flags = re.M)
        hist = {}
        for op in ops:
            hist[op] = hist.get(op, 0) + 1
        out["ops"] = dict(sorted(hist.items()))
        out["ds_load_b128"] = hist.get("ds_load_b128", 0) + hist.get("ds_read_b128", 0)
        out["ds_load_b64"] = hist.get("ds_load_b64", 0) + hist.get("ds_read_b64", 0)
        out["ds_load_b32"] = hist.get("ds_load_b32", 0) + hist.get("ds_read_b32", 0)
        out["ds_load_u8"] = sum(v for k, v in hist.items() if k.startswith(("ds_load_u8", "ds_read_u8")))
        out["ds_load_u16"] = sum(v for k, v in hist.items() if k.startswith(("ds_load_u16", "ds_read_u16")))
        out["ds_store"] = sum(v for k, v in hist.items() if k.startswith(("ds_store", "ds_write")))
        out["scratch_ops"] = sum(v for k, v in hist.items() if k.startswith("scratch_"))
        out["wmma"] = sum(v for k, v in hist.items() if k.startswith("v_wmma"))
    ttgir = asm.get("ttgir") or ""
    if isinstance(ttgir, bytes):
        ttgir = ttgir.decode(errors = "replace")
    if ttgir:
        out["ttgir_shared_layouts"] = sorted(set(re.findall(r"#ttg\.(?:swizzled_shared|shared|padded_shared)<\{[^}]*\}>",
                                                             ttgir)))[:6]
        out["ttgir_local_alloc"] = len(re.findall(r"ttg\.local_alloc", ttgir))
    md = getattr(ck, "metadata", None)
    for key in ("num_warps", "num_stages", "shared", "waves_per_eu", "matrix_instr_nonkdim", "schedule_hint"):
        if md is not None and hasattr(md, key):
            out["md_" + key] = getattr(md, key)
    for key in ("n_regs", "n_spills"):
        if getattr(ck, key, None) is not None:
            out[key] = getattr(ck, key)
    return out


def bits(torch, t):
    return t.view({1: torch.int8, 2: torch.int16, 4: torch.int32}[t.element_size()])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--isa-dir", default = None)
    ap.add_argument("--rounds", type = int, default = 9)
    ap.add_argument("--target-ms", type = float, default = 40.0)
    ap.add_argument("--shapes", default = "")
    a = ap.parse_args()
    sys.path.insert(0, a.backend)
    obs = {"rows": [], "isa": {}, "compile_errors": {}}
    t0 = time.time()
    try:
        import torch

        from core.inference import diffusion_native_w8a8_rdna as R
        from core.inference import diffusion_rdna_int8_tile_race as race
        obs["env"] = env_info(torch)
        obs["studio_cfg"] = {k: list(v) for k, v in R._CFG.items()}
        obs["race_tiles"] = [list(t) for t in race.RACE_TILES]
        obs["race_margin"] = race._RACE_MARGIN
        kern = R._kernels()
        fn = kern.w8a8_mm
        if a.isa_dir:
            os.makedirs(a.isa_dir, exist_ok = True)

        def launch(cfg, extra, xq, wq, xs, ws, bias, out):
            bm, bn, bk, gm, warps, stages = cfg
            m, k = xq.shape
            n = wq.shape[0]
            return fn[(kern.triton.cdiv(m, bm) * kern.triton.cdiv(n, bn),)](
                xq, wq, xs, ws, bias, out, m, n, k, HAS_BIAS = True, EVEN_K = k % bk == 0, BLOCK_M = bm,
                BLOCK_N = bn, BLOCK_K = bk, GROUP_M = gm, num_warps = warps, num_stages = stages,
                enable_fp_fusion = False, **extra)

        shapes = [s for s in SHAPES if not a.shapes or s[0] in a.shapes.split(",")]
        for name, m, k, n in shapes:
            g = torch.Generator(device = "cuda").manual_seed(m * 7 + k * 3 + n)
            mp = m + PARTIAL_EXTRA
            xq_all = torch.randint(-127, 128, (mp, k), generator = g, device = "cuda", dtype = torch.int8)
            wq = torch.randint(-127, 128, (n, k), generator = g, device = "cuda", dtype = torch.int8)
            xs_all = torch.rand(mp, generator = g, device = "cuda") * 1e-3 + 1e-4
            ws = torch.rand(n, generator = g, device = "cuda") * 1e-3 + 1e-4
            bias = torch.randn(n, generator = g, device = "cuda").to(torch.bfloat16)
            xq, xs = xq_all[:m].contiguous(), xs_all[:m].contiguous()
            today = tuple(R._mm_cfg(m, k))
            arms = [("today", today, {})]
            for t in race.RACE_TILES:
                if t != today:
                    arms.append(("race_" + "x".join(map(str, t)), t, {}))
            arms += BIG_ARMS
            row = {"shape": name, "m": m, "k": k, "n": n, "today": list(today),
                   "cfgs": {nm: [list(c), e] for nm, c, e in arms}, "exact": {}, "exact_partial": {}, "errors": {}}
            ref = torch.empty((m, n), device = "cuda", dtype = torch.bfloat16)
            ck = launch(today, {}, xq, wq, xs, ws, bias, ref)
            ref_p = torch.empty((mp, n), device = "cuda", dtype = torch.bfloat16)
            launch(today, {}, xq_all, wq, xs_all, ws, bias, ref_p)
            torch.cuda.synchronize()
            fns = {}
            for nm, cfg, extra in arms:
                key = f"{nm}|evenk{int(k % cfg[2] == 0)}"
                o = torch.empty_like(ref)
                torch.bitwise_not(bits(torch, ref), out = bits(torch, o))
                try:
                    ck = launch(cfg, extra, xq, wq, xs, ws, bias, o)
                    torch.cuda.synchronize()
                except Exception as exc:  # noqa: BLE001
                    row["errors"][nm] = f"{type(exc).__name__}: {str(exc)[:400]}"
                    obs["compile_errors"].setdefault(key, row["errors"][nm])
                    continue
                if key not in obs["isa"]:
                    try:
                        obs["isa"][key] = isa(ck, os.path.join(a.isa_dir, key.replace("|", "_") + ".s")
                                              if a.isa_dir else None)
                    except Exception as exc:  # noqa: BLE001
                        obs["isa"][key] = {"error": repr(exc)[:300]}
                row["exact"][nm] = bool(torch.equal(bits(torch, o), bits(torch, ref)))
                op = torch.empty_like(ref_p)
                torch.bitwise_not(bits(torch, ref_p), out = bits(torch, op))
                launch(cfg, extra, xq_all, wq, xs_all, ws, bias, op)
                torch.cuda.synchronize()
                row["exact_partial"][nm] = bool(torch.equal(bits(torch, op), bits(torch, ref_p)))
                del op
                fns[nm] = (lambda cfg = cfg, extra = extra, o = o: launch(cfg, extra, xq, wq, xs, ws, bias, o))
            fns["today_aa"] = fns["today"]
            # every arm that ran is timed (an inexact one is reported, never admitted)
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
            obs["rows"].append(row)
            del xq_all, wq, xq, fns, ref, ref_p
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        obs["error"] = traceback.format_exc()[-3000:]
    obs["seconds"] = round(time.time() - t0, 1)
    write(a.out, obs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
