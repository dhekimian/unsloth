#!/usr/bin/env python3
"""One process: gguf_grouped_mm (fused tile kernel) on the GPU vs a float64 dequant oracle, one orientation, one
launch variant, over many routings (E=16) and two formats. Observes only; writes JSON to --out after every case so
a HIP fault leaves the cases before it on disk. variant: 'default' (the state's own launch config) or 'warps4'
(every mm_kernel launch forced to num_warps=4)."""

import argparse
import json
import time

ap = argparse.ArgumentParser()
ap.add_argument("--orient", choices = ["fwd", "dx"], required = True)
ap.add_argument("--variant", choices = ["default", "warps4"], default = "default")
ap.add_argument("--out", required = True)
args = ap.parse_args()
rec = {"orient": args.orient, "variant": args.variant, "cases": {}, "launches": [], "stage": "import"}


def dump():
    with open(args.out, "w", encoding = "utf-8") as f:
        json.dump(rec, f, indent = 1, default = str)


dump()
import torch  # noqa: E402
import unsloth_zoo  # noqa: E402
from unsloth_zoo.gguf_kernels import GGMLType as T, GGML_TYPE_NAMES, dequantize_reference, gguf_grouped_mm  # noqa: E402
from unsloth_zoo.gguf_kernels import ops  # noqa: E402
from unsloth_zoo.gguf_kernels.testing import random_packed  # noqa: E402

p = torch.cuda.get_device_properties(0)
rec["device"] = {"name": p.name, "arch": getattr(p, "gcnArchName", None), "hip": torch.version.hip,
                 "torch": torch.__version__}
try:
    import triton
    rec["device"]["triton"] = triton.__version__
except Exception as e:  # noqa: BLE001
    rec["device"]["triton"] = repr(e)
rec["zoo_file"] = unsloth_zoo.__file__
real_tk = ops._tk


class Recorder:
    def __getitem__(self, grid):
        def launch(*a, **k):
            if args.variant == "warps4":
                k = {**k, "num_warps": 4}
            if len(rec["launches"]) < 4000:
                rec["launches"].append({"BLOCK_M": k.get("BLOCK_M"), "num_warps": k.get("num_warps"),
                                        "num_stages": k.get("num_stages"), "SCALAR_SCHED": k.get("SCALAR_SCHED"),
                                        "HOST_SCHED": k.get("HOST_SCHED"), "GROUPED": k.get("GROUPED"),
                                        "TYPE": k.get("TYPE")})
            return real_tk.mm_kernel[grid](*a, **k)
        return launch


class TK:
    mm_kernel = Recorder()

    def __getattr__(self, name):
        return getattr(real_tk, name)


ops._tk = TK()


def routings(E):
    g = torch.Generator().manual_seed(0)
    out = {
        "edges": [0, 1, 15, 16, 17, 33, 0, 64, 65, 2, 0, 31, 129, 1, 0, 3],
        "all_last": [0] * (E - 1) + [96],
        "all_first": [200] + [0] * (E - 1),
        "ones": [1] * E,
        "alt_empty": [0, 40] * (E // 2),
    }
    for r in (3, 20, 40, 100, 200):
        out[f"uniform{r}"] = [r] * E
    for seed, total in enumerate((64, 480, 1440, 3200)):
        w = torch.rand(E, generator = torch.Generator().manual_seed(seed)) ** 3
        c = torch.multinomial(w, total, replacement = True, generator = g).bincount(minlength = E)
        out[f"skew{total}"] = c.tolist()
    return out


rec["stage"] = "cases"
dump()
for ggml_type in (T.Q4_K, T.Q8_0):
    for E, N, K in ((16, 256, 512), (16, 768, 2048)):
        packed = random_packed(ggml_type, E * N, K, seed = 3, special = False).reshape(E, N, -1)
        w64 = dequantize_reference(packed, ggml_type, (E, N, K)).double()
        wbf = w64.to(torch.bfloat16).float()
        packed_g = packed.cuda()
        for rname, counts_l in routings(E).items():
            name = f"{GGML_TYPE_NAMES[ggml_type]}/{E}x{N}x{K}/{rname}"
            rec["current"] = name
            dump()
            t0 = time.time()
            counts = torch.tensor(counts_l, dtype = torch.int32)
            M = int(counts.sum())
            inner = K if args.orient == "fwd" else N
            x = (torch.randn(M, inner, generator = torch.Generator().manual_seed(M)) * 0.1).to(torch.bfloat16)
            n0 = len(rec["launches"])
            y = gguf_grouped_mm(x.cuda(), packed_g, ggml_type, (E, N, K), counts.cuda(), transpose_b = args.orient == "fwd")
            torch.cuda.synchronize()
            y = y.float().cpu()
            rows = torch.repeat_interleave(torch.arange(E), counts.long())
            b64 = w64[rows].transpose(1, 2) if args.orient == "fwd" else w64[rows]
            ref = torch.bmm(x.double().unsqueeze(1), b64).squeeze(1)
            bst = wbf[rows].transpose(1, 2) if args.orient == "fwd" else wbf[rows]
            stock = torch.bmm(x.float().unsqueeze(1), bst).squeeze(1).to(torch.bfloat16).double()
            den = float(ref.norm()) or 1.0
            rel = float((y.double() - ref).norm()) / den
            stock_rel = float((stock - ref).norm()) / den
            bad_rows = int(((y.double() - ref).abs().amax(1) > 10 * (stock - ref).abs().amax(1).clamp_min(1e-3)).sum())
            rec["cases"][name] = {"M": M, "finite": bool(torch.isfinite(y).all()), "rel": rel, "stock_rel": stock_rel,
                                  "bad_rows": bad_rows, "launches": len(rec["launches"]) - n0,
                                  "seconds": round(time.time() - t0, 3)}
            dump()
rec.pop("current", None)
rec["stage"] = "done"
dump()
