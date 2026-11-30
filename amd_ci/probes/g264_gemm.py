#!/usr/bin/env python3
"""G264: bf16 GEMM correctness per route (rocBLAS / hipBLASLt via the runtime setter) at Qwen3 training shapes.
Output tensors are pre-filled with NaN, so an element the kernel never wrote is counted. Reference: fp32 matmul of
the same bf16 inputs on the rocBLAS route. Observes only; JSON to --out."""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True)
args = ap.parse_args()
res: dict = {"env": {k: os.environ.get(k) for k in ("HIPBLASLT_WORKSPACE_SIZE", "TORCH_BLAS_PREFER_HIPBLASLT")}, "rows": []}

# (M, K, N): tokens x in x out. 0.6B hidden 1024 / inter 3072 / q 2048; 1.7B hidden 2048 / inter 6144; r=16 LoRA;
# M = 4*512, 4*1000 (odd), 4*2048; lm_head chunk 512 x 151936.
SHAPES = []
for M in (2048, 4000, 8192):
    SHAPES += [(M, 1024, 3072), (M, 3072, 1024), (M, 1024, 2048), (M, 2048, 6144), (M, 6144, 2048), (M, 2048, 16), (M, 16, 2048)]
SHAPES += [(512, 1024, 151936), (512, 2048, 151936), (508, 2048, 151936), (1, 2048, 6144), (1, 6144, 2048), (7, 1024, 3072)]


def main():
    import torch
    res["torch"] = torch.__version__
    res["hip"] = torch.version.hip
    res["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
    g = torch.Generator(device = "cuda").manual_seed(0)
    for (M, K, N) in SHAPES:
        a = torch.randn(M, K, device = "cuda", dtype = torch.bfloat16, generator = g)
        b = torch.randn(K, N, device = "cuda", dtype = torch.bfloat16, generator = g)
        bias = torch.randn(N, device = "cuda", dtype = torch.bfloat16, generator = g)
        bt = b.t().contiguous().t()  # same values, transposed storage (NT layout)
        torch.backends.cuda.preferred_blas_library("cublas")
        ref = a.float() @ b.float()
        refb = ref + bias.float()
        row = {"shape": [M, K, N]}
        for route, name in (("cublas", "rocblas"), ("cublaslt", "hipblaslt")):
            torch.backends.cuda.preferred_blas_library(route)
            row[name + "_pref"] = str(torch.backends.cuda.preferred_blas_library())
            r = {}
            for lay, fn in (("nn", lambda o: torch.mm(a, b, out = o)), ("nt", lambda o: torch.mm(a, bt, out = o)),
                            ("addmm", lambda o: torch.addmm(bias, a, b, out = o))):
                try:
                    o = torch.full((M, N), float("nan"), device = "cuda", dtype = torch.bfloat16)
                    fn(o)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(3):
                        fn(o)
                    torch.cuda.synchronize()
                    ms = (time.perf_counter() - t0) / 3 * 1000
                    o2 = torch.full((M, N), float("nan"), device = "cuda", dtype = torch.bfloat16)
                    fn(o2)
                    rr = refb if lay == "addmm" else ref
                    d = o2.float() - rr
                    r[lay] = {"nan": int(torch.isnan(o2).sum()), "rel_l2": float(d.nan_to_num(0).norm() / rr.norm()),
                              "max_abs": float(d.nan_to_num(0).abs().max()), "ms": round(ms, 4)}
                except Exception as e:  # noqa: BLE001
                    r[lay] = {"error": repr(e)[:300]}
            row[name] = r
        res["rows"].append(row)
        del a, b, bt, ref, refb
    torch.backends.cuda.preferred_blas_library("cublas")


try:
    main()
except Exception as e:  # noqa: BLE001
    res["error"] = repr(e)
    res["traceback"] = traceback.format_exc()[-3000:]
with open(args.out, "w", encoding = "utf-8") as fh:
    json.dump(res, fh, indent = 2)
