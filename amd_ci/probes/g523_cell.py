#!/usr/bin/env python3
"""Cell (one state): PR 21130 after-reduce LoRA gate on ROCm, kernel level.

  ORACLE  fp64 oracle per (dtype, shape, M, R, input kind): mean / max rel error of the tree's kernel and of the
          rocBLAS three-GEMM sequence, output sha256, determinism, the LORA_IN_REDUCE flag the reduce launch got.
  NEG     negative control: the kernel output times (1 + 2**-7), same error metric.
  EDGE    split-K cancellation and fp32 overflow edge cases per rank (16..128), K = 512 (split 2) and 2048 (split 8).
  VAR     compiled variants per call site (Qwen3-0.6B projections, M = 1..16 through skinny_decode_linear).
  BIGN    int32 offset boundary: N = 2**21 - 129, K = 1024, split 64, rank 128 through skinny_decode_linear,
          fp64 oracle on first / middle / last columns; N one past the guard must return None.
Prints HEADER / ORACLE / NEG / EDGE / VAR / BIGN JSON lines, then DONE."""
import hashlib
import json
import os
import sys

ck = sys.argv[1]
import unsloth  # noqa: E402
import unsloth_zoo  # noqa: E402
import torch  # noqa: E402
import triton  # noqa: E402
from unsloth.kernels import rocm_skinny_linear as S  # noqa: E402


def emit(tag, obj):
    print(tag + " " + json.dumps(obj), flush = True)


dev = torch.device("cuda")
src = open(S.__file__, encoding = "utf-8").read()
emit("HEADER", {"unsloth": unsloth.__file__, "unsloth_version": getattr(unsloth, "__version__", "?"),
                "zoo": unsloth_zoo.__file__, "zoo_version": getattr(unsloth_zoo, "__version__", "?"),
                "kernel": S.__file__, "torch": torch.__version__, "hip": torch.version.hip,
                "triton": triton.__version__, "os": os.name,
                "arch": torch.cuda.get_device_properties(0).gcnArchName,
                "gated": "block_r >= 64" in src, "supported": bool(S.skinny_linear_supported(dev))})

REAL_REDUCE = S._splitk_reduce_kernel
FLAGS = []


class _Rec:
    def __getitem__(self, grid):
        def run(*a, **k):
            FLAGS.append(bool(k.get("LORA_IN_REDUCE")))
            return REAL_REDUCE[grid](*a, **k)
        return run


def sha(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]


def rel(y, ref):
    d = (y.double() - ref).abs()
    den = ref.abs().mean().clamp_min(1e-30)
    return (d.mean() / den).item(), (d.max() / den).item()


RANKS = (16, 32, 48, 64, 96, 128)
SHAPES = [(100, 512), (1000, 1000), (1024, 1024), (2048, 1024), (3072, 1024), (1024, 3072), (2560, 2560)]
S._splitk_reduce_kernel = _Rec()
for dt in (torch.bfloat16, torch.float16):
    for N, K in SHAPES:
        for M in (1, 5, 16):
            for R in RANKS:
                for kind in ("randn", "outlier"):
                    g = torch.Generator(device = dev).manual_seed(N * 7 + K * 3 + M * 11 + R)
                    X = torch.randn(M, K, device = dev, generator = g)
                    if kind == "outlier":
                        X[:, :4] = 300.0
                    X = X.to(dt)
                    W = (torch.randn(N, K, device = dev, generator = g) * 0.02).to(dt)
                    A = (torch.randn(R, K, device = dev, generator = g) * 0.03).to(dt)
                    B = (torch.randn(N, R, device = dev, generator = g) * 0.01).to(dt)
                    s = 2.0
                    ref = X.double() @ W.double().t() + s * (X.double() @ A.double().t()) @ B.double().t()
                    FLAGS.clear()
                    y = S.skinny_linear(X, W, A, B, s)
                    flags = list(FLAGS)
                    y2 = S.skinny_linear(X, W, A, B, s)
                    seq = torch.matmul(X, W.t())
                    seq.addmm_(torch.mm(X, A.t()), B.t(), alpha = s)
                    em, ex = rel(y, ref)
                    bm, bx = rel(seq, ref)
                    row = {"dtype": str(dt), "N": N, "K": K, "M": M, "R": R, "kind": kind,
                           "split": S.pick_config(N, K)[3], "reduce_flags": flags,
                           "err_mean": em, "err_max": ex, "blas_mean": bm, "blas_max": bx,
                           "det": bool(torch.equal(y, y2)), "finite": bool(torch.isfinite(y).all()), "sha": sha(y)}
                    emit("ORACLE", row)
                    if kind == "randn" and M == 5:
                        nm, nx = rel((y.double() * (1 + 2**-7)), ref)
                        emit("NEG", {"dtype": str(dt), "N": N, "K": K, "R": R, "err_mean": nm, "err_max": nx})

for R in RANKS:
    for dt in (torch.bfloat16, torch.float16):
        for K in (512, 2048):
            N = 100
            X = torch.ones(4, K, dtype = dt, device = dev)
            A = torch.zeros(R, K, dtype = dt, device = dev)
            B = torch.zeros(N, R, dtype = dt, device = dev)
            B[:, 0] = 1
            W = torch.zeros(N, K, dtype = dt, device = dev)
            W[:, : K // 2], W[:, K // 2:] = 2**15, -(2**15)
            A[0, 0] = 2**-8
            FLAGS.clear()
            y1 = S.skinny_linear(X, W, A, B, 1.0).float()
            W.zero_()
            W[:, 0] = 1
            A[0, : K // 2], A[0, K // 2:] = 2, -2
            y2 = S.skinny_linear(X, W, A, B, 2.0**120).float()
            emit("EDGE", {"R": R, "K": K, "dtype": str(dt), "split": S.pick_config(N, K)[3], "reduce_flags": list(FLAGS),
                          "cancel_ok": bool((y1 == 2**-8).all()), "overflow_ok": bool((y2 == 1).all()),
                          "overflow_nan": int(torch.isnan(y2).sum())})
S._splitk_reduce_kernel = REAL_REDUCE


def n_variants(fn):
    try:
        dc = getattr(fn, "device_caches", None)
        if dc is not None:
            return sum(len(v[0]) for v in dc.values())
        return sum(len(v) for v in getattr(fn, "cache", {}).values())
    except Exception:  # noqa: BLE001
        return -100


def clear(fn):
    dc = getattr(fn, "device_caches", None)
    if dc is not None:
        dc.clear()
    elif hasattr(fn, "cache"):
        fn.cache.clear()


PROJ = [("q", 2048, 1024), ("k", 1024, 1024), ("v", 1024, 1024), ("o", 1024, 2048),
        ("gate", 3072, 1024), ("up", 3072, 1024), ("down", 1024, 3072)]
dt = torch.bfloat16
for R in RANKS + (None,):
    for name, N, K in PROJ:
        torch.manual_seed(R or 0)
        W = (torch.randn(N, K, device = dev) * 0.02).to(dt)
        A = (torch.randn(R, K, device = dev) * 0.03).to(dt) if R else None
        B = (torch.randn(N, R, device = dev) * 0.01).to(dt) if R else None
        clear(S._skinny_linear_kernel)
        clear(S._splitk_reduce_kernel)
        took = 0
        with torch.inference_mode():
            for M in range(1, 17):
                X = torch.randn(M, 1, K, device = dev).to(dt)
                took += S.skinny_decode_linear(X, W, A, B, 2.0, None) is not None
        emit("VAR", {"R": R, "proj": name, "N": N, "K": K, "split": S.pick_config(N, K)[3], "took": took,
                     "main": n_variants(S._skinny_linear_kernel), "reduce": n_variants(S._splitk_reduce_kernel)})

# int32 boundary of the guarded entry point, rank 128, split 64.
try:
    torch.cuda.empty_cache()
    N, K, R, M = 2**21 - 129, 1024, 128, 2
    old = S._FORCED
    S._FORCED = (64, 16, 2, 64, 2)
    g = torch.Generator(device = dev).manual_seed(0)
    W = torch.empty(N, K, dtype = dt, device = dev).normal_(0, 0.02, generator = g)
    A = (torch.randn(R, K, device = dev, generator = g) * 0.03).to(dt)
    B = torch.empty(N, R, dtype = dt, device = dev).normal_(0, 0.01, generator = g)
    X = torch.randn(M, 1, K, device = dev, generator = g).to(dt)
    with torch.inference_mode():
        y = S.skinny_decode_linear(X, W, A, B, 2.0, None)
        res = {"N": N, "K": K, "R": R, "split": 64, "took": y is not None}
        if y is not None:
            xa = X[:, 0].double() @ A.double().t()
            for tag, lo in (("first", 0), ("mid", N // 2 - 512), ("last", N - 1024)):
                cols = slice(lo, lo + 1024)
                ref = X[:, 0].double() @ W[cols].double().t() + 2.0 * xa @ B[cols].double().t()
                seq = torch.matmul(X[:, 0], W[cols].t())
                seq.addmm_(torch.mm(X[:, 0], A.t()), B[cols].t(), alpha = 2.0)
                res[tag] = {"err_mean": rel(y[:, 0, cols], ref)[0], "err_max": rel(y[:, 0, cols], ref)[1],
                            "blas_mean": rel(seq, ref)[0], "blas_max": rel(seq, ref)[1]}
            res["finite"] = bool(torch.isfinite(y).all())
        del y
        W2 = torch.empty(N + 1, K, dtype = dt, device = dev)
        B2 = torch.empty(N + 1, R, dtype = dt, device = dev)
        del W, B
        res["past_guard_rejected"] = S.skinny_decode_linear(X, W2, A, B2, 2.0, None) is None
        del W2, B2
    S._FORCED = old
    emit("BIGN", res)
except Exception as e:  # noqa: BLE001
    emit("BIGN", {"error": repr(e)[:400]})
print("DONE", flush = True)
