#!/usr/bin/env python3
"""Studio's RDNA W8A8 int8 GEMM (diffusion_native_w8a8_rdna.w8a8_mm) at Studio's DiT GEMM shapes: per tile, the
compiled kernel's register use and spills (Triton n_regs / n_spills and the AMDGCN metadata) and its op time.

Tiles: the static table (_CFG mm_large / mm_large_short_k / mm_small, the one this shape picks marked "today") and the
tile race's candidates. Every tile's output is checked torch.equal against today's tile. Writes JSON to --out.

  python w8a8_spills.py --backend <checkout>/studio/backend --out spills.json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import traceback
from pathlib import Path

# (label, M, N, K): FLUX.3 / FLUX.2 klein (dim 3072, mlp 9216; single blocks fused 27648 / 12288) and
# Qwen-Image-2.1 (dim 4096, mlp 12288) at 1024^2 (4096 image tokens, +512 / +256 text), text-stream rows (512).
SHAPES = (
    ("klein img qkv", 4096, 9216, 3072),
    ("klein img out", 4096, 3072, 3072),
    ("klein img mlp up", 4096, 18432, 3072),
    ("klein img mlp down", 4096, 3072, 9216),
    ("klein single fused in", 4608, 27648, 3072),
    ("klein single out", 4608, 3072, 12288),
    ("q21 img qkv", 4096, 12288, 4096),
    ("q21 img out", 4096, 4096, 4096),
    ("q21 img mlp down", 4096, 4096, 12288),
    ("klein txt qkv", 512, 9216, 3072),
    ("klein txt out", 512, 3072, 3072),
)
META_KEYS = ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count", "private_segment_fixed_size",
             "agpr_count", "lds_size", "group_segment_fixed_size")
COMMENT_KEYS = ("NumVgprs", "NumSgprs", "ScratchSize", "Occupancy", "NumVGPRsForWavesPerEU", "LDSByteSize",
                "codeLenInByte")


def asm_facts(ck) -> dict:
    out: dict = {}
    for attr in ("n_regs", "n_spills", "n_max_threads"):
        v = getattr(ck, attr, None)
        if v is not None:
            try:
                out[attr] = int(v)
            except Exception:  # noqa: BLE001
                out[attr] = str(v)[:40]
    asm = getattr(ck, "asm", None) or {}
    text = None
    for key in ("amdgcn", "gcn"):
        try:
            if key in asm:
                text = asm[key]
                break
        except Exception:  # noqa: BLE001
            pass
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    if text:
        for k in META_KEYS:
            m = re.search(r"\.%s:\s*(\d+)" % re.escape(k), text)
            if m:
                out[k] = int(m.group(1))
        for k in COMMENT_KEYS:
            m = re.search(r";\s*%s:\s*(\d+)" % re.escape(k), text)
            if m:
                out["c_" + k] = int(m.group(1))
        out["scratch_ops"] = len(re.findall(r"\b(?:scratch|buffer)_(?:store|load)_dword", text))
    else:
        out["asm"] = "missing"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--reps", type = int, default = 15)
    ap.add_argument("--inner", type = int, default = 5)
    a = ap.parse_args()
    out = Path(a.out)
    rec: dict = {"rows": [], "tiles": {}}

    def save():
        out.write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")

    sys.path.insert(0, a.backend)
    try:
        import torch
        import triton

        rec["triton"] = triton.__version__
        rec["torch"] = torch.__version__
        from core.inference import diffusion_native_w8a8_rdna as R
        from core.inference import diffusion_rdna_int8_tile_race as race

        rec["cfg"] = {k: list(v) for k, v in R._CFG.items()}
        rec["race_tiles"] = [list(t) for t in race.RACE_TILES]
        kern = R._kernels()
        if kern is None:
            rec["error"] = "Studio _kernels() returned None (no Triton)"
            save()
            return 0
    except Exception as exc:  # noqa: BLE001
        rec["error"] = repr(exc)[:600]
        rec["traceback"] = traceback.format_exc()[-3000:]
        save()
        return 0

    dev = torch.device("cuda", 0)
    named = {"mm_large": tuple(R._CFG["mm_large"]), "mm_large_short_k": tuple(R._CFG["mm_large_short_k"]),
             "mm_small": tuple(R._CFG["mm_small"])}
    for i, t in enumerate(race.RACE_TILES):
        named.setdefault(f"race{i}", tuple(t))

    def launch(cfg, xq, xs, wq, ws, bias, c, m, n, k):
        bm, bn, bk, gm, warps, stages = cfg
        return kern.w8a8_mm[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](
            xq, wq, xs, ws, bias, c, m, n, k, HAS_BIAS = True, EVEN_K = k % bk == 0, BLOCK_M = bm,
            BLOCK_N = bn, BLOCK_K = bk, GROUP_M = gm, num_warps = warps, num_stages = stages,
            enable_fp_fusion = False)

    for label, m, n, k in SHAPES:
        row: dict = {"label": label, "M": m, "N": n, "K": k, "today": None, "tiles": {}}
        try:
            today = R._mm_cfg(m, k)
            row["today"] = next((nm for nm, t in named.items() if t == tuple(today)), str(today))
            g = torch.Generator(device = "cpu").manual_seed(m * 7 + n + k)
            xq = torch.randint(-127, 128, (m, k), generator = g, dtype = torch.int8).to(dev)
            wq = torch.randint(-127, 128, (n, k), generator = g, dtype = torch.int8).to(dev)
            xs = (torch.rand(m, generator = g) * 1e-2 + 1e-4).to(dev)
            ws = (torch.rand(n, generator = g) * 1e-2 + 1e-4).to(dev)
            bias = torch.randn(n, generator = g).to(torch.bfloat16).to(dev)
            outs = {}
            # small-M rows only for the tiles that serve them; large rows for every large tile
            cands = [nm for nm in named if (nm == "mm_small") == (m < 1024) or nm == row["today"]]
            for nm in cands:
                cfg = named[nm]
                c = torch.empty((m, n), device = dev, dtype = torch.bfloat16)
                t0 = time.perf_counter()
                ck = launch(cfg, xq, xs, wq, ws, bias, c, m, n, k)
                torch.cuda.synchronize()
                ent = {"cfg": list(cfg), "first_call_s": round(time.perf_counter() - t0, 3)}
                if ck is not None and hasattr(ck, "asm"):
                    ent.update(asm_facts(ck))
                else:
                    ent["asm"] = f"launch returned {type(ck).__name__}"
                rec["tiles"].setdefault(nm, {k2: v for k2, v in ent.items() if k2 not in ("first_call_s",)})
                outs[nm] = c
                row["tiles"][nm] = ent
            ref = outs[row["today"]]
            for nm, c in outs.items():
                row["tiles"][nm]["equal_today"] = bool(torch.equal(c, ref))
            # interleaved timing, rotating order
            times = {nm: [] for nm in outs}
            names = list(outs)
            for r in range(a.reps):
                order = names[r % len(names):] + names[:r % len(names)]
                for nm in order:
                    c = outs[nm]
                    s, e = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                    torch.cuda.synchronize()
                    s.record()
                    for _ in range(a.inner):
                        launch(named[nm], xq, xs, wq, ws, bias, c, m, n, k)
                    e.record()
                    torch.cuda.synchronize()
                    times[nm].append(s.elapsed_time(e) / a.inner)
            for nm, ts in times.items():
                med = statistics.median(ts)
                row["tiles"][nm]["ms"] = round(med, 4)
                row["tiles"][nm]["spread"] = round((max(ts) - min(ts)) / med, 4)
                row["tiles"][nm]["tops"] = round(2.0 * m * n * k / (med * 1e-3) / 1e12, 2)
            tm = row["tiles"][row["today"]]["ms"]
            best = min(outs, key = lambda nm: row["tiles"][nm]["ms"] if row["tiles"][nm]["equal_today"] else 1e9)
            row["best_equal"] = best
            row["best_speedup"] = round(tm / row["tiles"][best]["ms"], 4)
            del outs, xq, wq
            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            row["error"] = repr(exc)[:600]
            row["traceback"] = traceback.format_exc()[-2000:]
        rec["rows"].append(row)
        save()
        print("ROW", json.dumps({x: row.get(x) for x in ("label", "today", "best_equal", "best_speedup", "error")}),
              flush = True)
    rec["done"] = True
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
