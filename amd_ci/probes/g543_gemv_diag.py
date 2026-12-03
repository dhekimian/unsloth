"""G543 diagnostic: one-row GGUF GEMV (gemv_kernel) vs an fp64 CPU oracle.

usage: python gemv_diag.py <zoo checkout> <out.json> [--types Q8_0,Q4_K] [--quick]
1. The exact test_cuda_strided_bias_matches_reference case (seed 0, N=16, K=256, fp16 x, bias = store[::2]): kernel
   output, fp64 oracle (packed + x + bias moved to CPU), per-column error, and the dense-bias / no-bias calls.
2. A sweep: format x dtype (fp16, bf16, fp32) x shape x SPLIT (the kernel's split-group vs flat layout), each launched
   straight through gemv_kernel, error normalised by max |ref|. Also dequantize_gguf vs the reference decode.
Works on CPU under TRITON_INTERPRET=1 (device cpu) and on a GPU."""
import json
import os
import sys
import traceback

zoo = sys.argv[1]
out_path = sys.argv[2]
sys.path.insert(0, zoo)
import torch  # noqa: E402

dev = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
import unsloth_zoo  # noqa: E402
from unsloth_zoo.gguf_kernels import ops, gguf_linear, dequantize_gguf  # noqa: E402
from unsloth_zoo.gguf_kernels import triton_kernels as tk  # noqa: E402
from unsloth_zoo.gguf_kernels.formats import GGML_BLOCK, GGMLType as T, ggml_row_bytes  # noqa: E402
from unsloth_zoo.gguf_kernels.reference import dequantize_reference  # noqa: E402
from unsloth_zoo.gguf_kernels.testing import random_packed  # noqa: E402

try:
    import triton
    tv = triton.__version__
except Exception:
    tv = None
res = {"zoo_file": unsloth_zoo.__file__, "zoo_version": getattr(unsloth_zoo, "__version__", None), "device": dev,
       "torch": torch.__version__, "hip": torch.version.hip, "triton": tv}
if dev == "cuda":
    p = torch.cuda.get_device_properties(0)
    res["gpu"] = {"name": p.name, "arch": getattr(p, "gcnArchName", None), "cap": list(torch.cuda.get_device_capability())}
    res["gemv_split"] = {n: ops._gemv_split(getattr(T, n)) for n in ("Q8_0", "Q4_K", "Q4_1", "Q4_0")}


def dump():
    with open(out_path, "w", encoding = "utf-8") as f:
        json.dump(res, f, indent = 1, default = str)


def oracle(packed, t, N, K, x, bias):
    w = dequantize_reference(packed.cpu(), t, (N, K), torch.float32).double()
    r = x.cpu().double() @ w.t()
    return r + (bias.cpu().double() if bias is not None else 0)


def stats(y, ref):
    d = (y.cpu().double() - ref).abs()
    scale = ref.abs().max().item() + 1e-30
    bad = (d > 5e-2 + 2e-2 * ref.abs())
    return {"max_abs": d.max().item(), "rel_to_max": d.max().item() / scale,
            "max_rel": (d / (ref.abs() + 1e-6)).max().item(),
            "bad_cols": bad.nonzero()[:, -1].tolist()[:64], "n_bad": int(bad.sum()), "numel": d.numel(),
            "finite": bool(torch.isfinite(y).all())}


# 1. the failing test case, verbatim
try:
    N, K = 16, 256
    torch.manual_seed(0)
    t = T.Q8_0
    packed = random_packed(t, N, K, special = False, device = dev)
    x = torch.randn(1, K, dtype = torch.float16, device = dev)
    store = torch.randn(2 * N, dtype = torch.float16, device = dev)
    bias = store[::2]
    y = gguf_linear(x, packed, t, (N, K), bias)
    yd = gguf_linear(x, packed, t, (N, K), bias.contiguous())
    yn = gguf_linear(x, packed, t, (N, K), None)
    ref = oracle(packed, t, N, K, x, bias)
    refn = oracle(packed, t, N, K, x, None)
    # the test's own (GPU fp32) reference, to rule the reference out
    wt = dequantize_reference(packed, t, (N, K), torch.float32)
    test_ref = (x.float() @ wt.t() + bias.float())
    res["exact_case"] = {
        "y": y.float().cpu().tolist(), "oracle": ref.tolist(), "test_ref": test_ref.cpu().tolist(),
        "strided": stats(y, ref), "dense_bias": stats(yd, ref), "no_bias": stats(yn, refn),
        "test_ref_vs_oracle": stats(test_ref, ref), "strided_eq_dense": bool(torch.equal(y, yd)),
    }
except Exception:
    res["exact_case"] = {"error": traceback.format_exc()[-3000:]}
dump()

# 2. sweep through gemv_kernel directly, SPLIT both ways
types = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] else [
    "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ2_XXS", "IQ2_XS", "IQ2_S",
    "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_NL", "IQ4_XS", "TQ1_0", "TQ2_0", "MXFP4", "NVFP4", "Q1_0", "Q2_0",
    "F8_E4M3"]
quick = "--quick" in sys.argv
dtypes = [torch.float16, torch.bfloat16, torch.float32]
if dev == "cpu":
    dtypes = [torch.float16, torch.float32]
sweep = {}
table = ops._table(torch.empty(1, device = dev).device) if dev == "cuda" else ops._table(torch.device("cpu"))
for name in types:
    t = getattr(T, name, None)
    if t is None or t not in GGML_BLOCK:
        continue
    qk, bs = GGML_BLOCK[t]
    shapes = [(16, 256 if qk <= 256 else qk), (72, qk * (4 if qk < 256 else 2)), (40, qk * (16 if qk < 256 else 4))]
    if quick:
        shapes = shapes[:1]
    for (N, K) in shapes:
        if K % qk:
            K = qk * max(1, K // qk)
        packed = random_packed(t, N, K, seed = 0, special = False, device = dev)
        w = dequantize_reference(packed.cpu(), t, (N, K), torch.float32).double()
        for dt in dtypes:
            g = torch.Generator().manual_seed(N + K)
            xc = torch.randn(1, K, generator = g).to(dt)
            bc = torch.randn(N, generator = g).to(dt)
            ref = xc.double() @ w.t() + bc.double()
            x = xc.to(dev)
            b = bc.to(dev)
            for split in (True, False):
                key = f"{name}|{N}x{K}|{str(dt).split('.')[-1]}|{'split' if split else 'flat'}"
                try:
                    out = torch.empty(1, N, dtype = dt, device = dev)
                    NB = max(1, 512 // qk)
                    tk.gemv_kernel[(-(-N // 4),)](
                        x, packed, out, b, table, N, K, ggml_row_bytes(t, K),
                        TYPE = t, QK = qk, BS = bs, HAS_BIAS = True, BLOCK_N = 4, NB = NB, SPLIT = split,
                        num_warps = 4, enable_fp_fusion = True)
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    s = stats(out, ref)
                    sweep[key] = {"rel_to_max": s["rel_to_max"], "max_abs": s["max_abs"], "n_bad": s["n_bad"],
                                  "bad_cols": s["bad_cols"][:16], "finite": s["finite"]}
                except Exception as e:
                    sweep[key] = {"error": repr(e)[:500]}
            # dequantize kernel too (shared decode)
            if dt != torch.float32:
                try:
                    wd = dequantize_gguf(packed, t, (N, K), dt)
                    dd = (wd.cpu().double() - w).abs().max().item() / (w.abs().max().item() + 1e-30)
                    sweep[f"{name}|{N}x{K}|{str(dt).split('.')[-1]}|dequant"] = {"rel_to_max": dd}
                except Exception as e:
                    sweep[f"{name}|{N}x{K}|{str(dt).split('.')[-1]}|dequant"] = {"error": repr(e)[:300]}
    res["sweep"] = sweep
    dump()
res["sweep_bad"] = {k: v for k, v in sweep.items() if v.get("error") or v.get("rel_to_max", 0) > 1e-2 or not v.get("finite", True)}
res["done"] = True
dump()
print("G543_DIAG_DONE", len(sweep), "cells", len(res["sweep_bad"]), "bad")
