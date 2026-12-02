#!/usr/bin/env python3
"""G404: unsloth_zoo GGUF grouped mm_kernel (masked vector COUNTS load + tl.cumsum row schedule) on this GPU.

One case per process: E experts, a GGUF type, rows per expert (picks BLOCK_M and so warps in _mm_launch), and the
orientation (transpose_b: x @ W[e]^T, else x @ W[e]). The packed Triton path is launched through ops._mm_launch
(what gguf_grouped_mm runs when the fused path is on, without its silent fallback) repeatedly; every checked launch
is compared with an fp64 oracle built from dequantize_reference. JSON to --out.
"""
import argparse
import json
import sys
import time
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--E", type = int, default = 16)
    ap.add_argument("--type", default = "Q4_K")
    ap.add_argument("--N", type = int, default = 256)
    ap.add_argument("--K", type = int, default = 512)
    ap.add_argument("--rows", type = int, default = 48, help = "mean rows per expert")
    ap.add_argument("--trans", type = int, default = 1)
    ap.add_argument("--checks", type = int, default = 30)
    ap.add_argument("--burst", type = int, default = 60)
    ap.add_argument("--checks2", type = int, default = 5)
    ap.add_argument("--seed", type = int, default = 3)
    args = ap.parse_args()
    res = {"args": vars(args), "phase": "import", "rel": [], "bad": None}

    def dump():
        with open(args.out, "w", encoding = "utf-8") as fh:
            json.dump(res, fh, indent = 2, default = str)

    dump()
    try:
        import unsloth  # noqa: F401
        import torch
        import triton
        import unsloth_zoo
        from unsloth_zoo.gguf_kernels import GGMLType, dequantize_reference
        from unsloth_zoo.gguf_kernels import ops as gops
        from unsloth_zoo.gguf_kernels.testing import random_packed

        props = torch.cuda.get_device_properties(0)
        res["env"] = {"torch": torch.__version__, "hip": torch.version.hip, "triton": triton.__version__,
                      "arch": getattr(props, "gcnArchName", None), "unsloth": unsloth.__file__,
                      "unsloth_zoo": unsloth_zoo.__file__}
        T = getattr(GGMLType, args.type)
        E, N, K, trans = args.E, args.N, args.K, bool(args.trans)
        g = torch.Generator().manual_seed(args.seed)
        packed_cpu = random_packed(T, E * N, K, seed = args.seed, special = False).reshape(E, N, -1)
        w32 = dequantize_reference(packed_cpu, T, (E, N, K)).double().cuda()
        packed = packed_cpu.cuda()
        counts = torch.randint(0, 2 * args.rows + 1, (E,), generator = g)
        counts[1] = 0  # an empty expert
        counts = counts.to(torch.int32).cuda()
        M = int(counts.sum())
        inner, outer = (K, N) if trans else (N, K)
        x = torch.randn(M, inner, generator = g).to(torch.bfloat16).cuda()
        rows = torch.repeat_interleave(torch.arange(E, device = "cuda"), counts.long())
        W = w32[rows]
        ref = torch.bmm(x.double().unsqueeze(1), W.transpose(1, 2) if trans else W).squeeze(1)
        stock = torch.bmm(x.unsqueeze(1), (W.transpose(1, 2) if trans else W).to(torch.bfloat16)).squeeze(1)
        rn = float(ref.norm())
        res["stock_rel"] = float((stock.double() - ref).norm() / rn)
        res["fused_ok"] = bool(gops._fused_ok(x, T))
        res["M"], res["counts"] = M, counts.tolist()
        thr = max(1e-2, 4 * res["stock_rel"])
        res["thr"] = thr

        def launch():
            out = torch.empty((M, outer), dtype = x.dtype, device = "cuda")
            return gops._mm_launch(x, packed, T, out, None, counts, M, outer, inner, E, N, trans, True)

        res["phase"] = "run"
        dump()

        def check(tag, i):
            o = launch()
            torch.cuda.synchronize()
            r = float((o.double() - ref).norm() / rn)
            res["rel"].append(r)
            if (r != r or r > thr) and res["bad"] is None:
                res["bad"] = f"{tag}{i}"

        t0 = time.time()
        check("c", 0)
        res["first_s"] = round(time.time() - t0, 2)
        res["block_m_cap"] = {str(k): v for k, v in gops._MM_BLOCK_M_CAP.items()}
        for i in range(1, args.checks):
            check("c", i)
        for _ in range(args.burst):
            launch()
        torch.cuda.synchronize()
        for i in range(args.checks2):
            check("b", i)
        rel = res.pop("rel")
        res.update(n_checked = len(rel), max_rel = max(rel), n_bad = sum(1 for r in rel if r != r or r > thr),
                   status = "bad" if res["bad"] else "ok", rel_head = rel[:5])
        res["phase"] = "done"
    except Exception as e:  # noqa: BLE001
        res.pop("rel", None)
        res["error"] = f"{type(e).__name__}: {e}"[:1500]
        res["traceback"] = traceback.format_exc()[-3000:]
        res["status"] = "error"
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
