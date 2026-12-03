#!/usr/bin/env python3
"""One process: NF4 2-16 row decode linear on gfx1151, Qwen3-4B shapes. Arms per (shape, M):
  deq   fast_dequantize(W.t()) + torch.matmul (what fast_linear_forward runs today on ROCm for 2-16 rows)
  bnb   bnb.matmul_4bit (bitsandbytes' own route)
  fll   fast_linear_forward on a Linear4bit (whatever this tree routes)
  mma   nf4_gemm_rows (tl.dot), default config, called directly
  gemv  gemv_nf4_rows forced (one row per program above 4 on ROCm)
Correctness vs an fp32 reference of the exact dequantized weight (3 seeds), bitwise weight check through one-hot
rows, timing as HIP graph replay and as eager back-to-back launches (events), interleaved, 5 repeats.
Prints HEADER / ACC / ONEHOT / TIME / SWEEP JSON lines."""
import json
import os
import statistics
import sys
import time

ck = sys.argv[1]
import unsloth  # noqa: E402
import unsloth_zoo  # noqa: E402
import torch  # noqa: E402
import bitsandbytes as bnb  # noqa: E402
from unsloth.kernels import utils as U  # noqa: E402
from unsloth.kernels import nf4_gemm_rows as R  # noqa: E402
from unsloth.kernels import nf4_gemv as G  # noqa: E402


def emit(tag, obj):
    print(tag + " " + json.dumps(obj), flush = True)


dev = torch.device("cuda", 0)
emit("HEADER", {"unsloth": unsloth.__file__, "zoo": unsloth_zoo.__file__,
                "zoo_version": getattr(unsloth_zoo, "__version__", "?"), "kernel": R.__file__,
                "torch": torch.__version__, "hip": torch.version.hip,
                "triton": __import__("triton").__version__,
                "arch": torch.cuda.get_device_properties(0).gcnArchName,
                "bnb": bnb.__file__, "bnb_version": getattr(bnb, "__version__", "?"),
                "bnb_shim": bool(getattr(bnb, "__unsloth_shim__", False)),
                "use_nf4_kernels": U._USE_NF4_KERNELS, "triton_gemv_eager": U._TRITON_GEMV_EAGER,
                "shim_rows": U._SHIM_ROWS, "rocm_nf4_rows": getattr(U, "_ROCM_NF4_ROWS", None),
                "gemv_max_rows": U._GEMV_MAX_ROWS})

SHAPES = {"q": (4096, 2560), "kv": (1024, 2560), "o": (2560, 4096), "gate_up": (9728, 2560), "down": (2560, 9728)}
MS = [2, 4, 8, 16]
dtype = torch.bfloat16


def make(N, K, seed, dt = dtype):
    g = torch.Generator(device = "cpu").manual_seed(seed)
    W = (torch.randn(N, K, generator = g) * 0.02).to(dt)
    lin = bnb.nn.Linear4bit(K, N, bias = False, compute_dtype = dt, quant_type = "nf4",
                            compress_statistics = True, quant_storage = torch.uint8)
    lin.weight = bnb.nn.Params4bit(W, requires_grad = False, quant_type = "nf4", compress_statistics = True,
                                   blocksize = 64)
    lin = lin.to(dev)
    return lin


def unpack(lin):
    W = lin.weight
    qs = W.quant_state
    absmax, shape, qdtype, blocksize, code, code2, absmax2, offset, blocksize2 = U._unpack_quant_state(qs)
    return W, qs, (absmax, code2, absmax2, offset, code, blocksize, blocksize2, shape)


def arms(lin, X2):
    W, qs, a = unpack(lin)
    M, K = X2.shape
    N = int(qs.shape[0])
    X3 = X2.view(M, 1, K)
    gout = torch.empty((M, 1, N), dtype = X2.dtype, device = dev)

    def deq():
        Wd = U.fast_dequantize(W.t(), qs, use_global_buffer = True, dtype = X3.dtype)
        return torch.matmul(X3, Wd)

    def bnbm():
        return bnb.matmul_4bit(X3, W.t(), quant_state = qs)

    def fll():
        return U.fast_linear_forward(lin, X3)

    def mma():
        return R.nf4_gemm_rows(X2, W, *a)

    def gemv():
        return G.gemv_nf4_rows(X3, W, *a, gout)

    return {"deq": deq, "bnb": bnbm, "fll": fll, "mma": mma, "gemv": gemv}


def time_arm(f, mode, n = 20):
    torch.cuda.synchronize()
    if mode == "graph":
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                f()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(n):
                f()
        g.replay()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        e0.record()
        for _ in range(5):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) * 1000 / (5 * n)
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n * 5):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e6 / (n * 5)


with torch.inference_mode():
    # 1) accuracy, 3 seeds, bf16 (and fp16 on two shapes)
    for name, (N, K) in SHAPES.items():
        for dt in ([torch.bfloat16, torch.float16] if name in ("kv", "down") else [torch.bfloat16]):
            for seed in (0, 1, 2):
                lin = make(N, K, 100 + seed, dt)
                W, qs, a = unpack(lin)
                Wd = U.fast_dequantize(W, qs, dtype = dt)  # (N, K) exact dequantized values
                for M in MS:
                    g = torch.Generator(device = "cpu").manual_seed(seed * 100 + M)
                    X2 = torch.randn(M, K, generator = g).to(dt).to(dev)
                    ref = X2.float() @ Wd.float().t()
                    rec = {"shape": name, "N": N, "K": K, "M": M, "dtype": str(dt), "seed": seed}
                    outs = {}
                    for an, f in arms(lin, X2).items():
                        try:
                            o = f()
                            o = o.reshape(M, N) if o is not None else None
                        except Exception as e:  # noqa: BLE001
                            rec[an] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                            continue
                        if o is None:
                            rec[an] = {"none": True}
                            continue
                        outs[an] = o
                        d = (o.float() - ref).abs()
                        rec[an] = {"max_err": float(d.max()), "mean_err": float(d.mean()),
                                   "nonfinite": int((~torch.isfinite(o)).sum())}
                    if "deq" in outs:
                        for an, o in outs.items():
                            rec[an]["neq_deq"] = int((o != outs["deq"]).sum())
                    rec["ref_absmax"] = float(ref.abs().max())
                    rec["ulp"] = float(ref.abs().max()) * torch.finfo(dt).eps
                    emit("ACC", rec)
                del lin
    # 2) one-hot rows: the kernel's dequantized weight vs fast_dequantize, bitwise (one nonzero product per sum)
    for name in ("kv", "o"):
        N, K = SHAPES[name]
        lin = make(N, K, 7)
        W, qs, a = unpack(lin)
        Wd = U.fast_dequantize(W, qs, dtype = dtype)
        bad = 0
        for k0 in range(0, K, 16):
            X2 = torch.zeros(16, K, dtype = dtype, device = dev)
            X2[torch.arange(16), k0 + torch.arange(16)] = 1
            o = R.nf4_gemm_rows(X2, W, *a)
            bad += int((o != Wd[:, k0:k0 + 16].t()).sum())
        emit("ONEHOT", {"shape": name, "N": N, "K": K, "mismatches": bad, "elements": N * K})
        del lin
    # 3) timing, interleaved arms, 5 repeats
    lins = {name: make(N, K, 11) for name, (N, K) in SHAPES.items()}
    for mode in ("graph", "eager"):
        for name, (N, K) in SHAPES.items():
            for M in MS:
                X2 = torch.randn(M, K, dtype = dtype, device = dev)
                fs = arms(lins[name], X2)
                ts = {an: [] for an in fs}
                for rep in range(5):
                    order = list(fs) if rep % 2 == 0 else list(fs)[::-1]
                    for an in order:
                        try:
                            ts[an].append(time_arm(fs[an], mode))
                        except Exception as e:  # noqa: BLE001
                            ts[an].append(None)
                            ts.setdefault("_errors", []).append(f"{an}: {type(e).__name__}: {str(e)[:160]}")
                med = {an: (statistics.median(v) if v and all(x is not None for x in v) else None)
                       for an, v in ts.items() if an != "_errors"}
                emit("TIME", {"mode": mode, "shape": name, "N": N, "K": K, "M": M, "us": ts, "median_us": med,
                              "gbps_mma": (N * K / 2 / (med["mma"] * 1e-6) / 1e9) if med.get("mma") else None})
    # 4) mma config sweep at M = 8 and 16 (graph replay)
    if os.environ.get("NF4R_SWEEP", "1") == "0":
        print("DONE", flush = True)
        sys.exit(0)
    configs = [(32, 128, 1, 4, 2), (64, 128, 1, 4, 2), (128, 128, 1, 4, 2), (64, 256, 1, 4, 2),
               (64, 128, 2, 4, 2), (64, 128, 4, 4, 2), (32, 128, 4, 4, 2), (64, 128, 1, 8, 2),
               (64, 128, 1, 4, 1), (128, 64, 1, 4, 2), (32, 64, 4, 2, 2), (16, 128, 1, 2, 2),
               (16, 256, 2, 4, 2), (32, 256, 2, 4, 2), (32, 64, 4, 2, 2), (16, 64, 4, 2, 2),
               (16, 64, 4, 1, 2), (16, 64, 8, 1, 2), (32, 64, 8, 2, 2), (32, 64, 2, 2, 2), (16, 64, 2, 1, 1),
               (32, 64, 4, 1, 2), (64, 64, 4, 2, 2), (32, 64, 4, 2, 1), (32, 64, 4, 2, 3)]
    for name, (N, K) in SHAPES.items():
        W, qs, a = unpack(lins[name])
        for M in (8, 16):
            X2 = torch.randn(M, K, dtype = dtype, device = dev)
            ref = R.nf4_gemm_rows(X2, W, *a).float()
            auto = R._auto_config(N, K, 64)
            res = []
            for cfg in configs:
                R._FORCED = cfg
                try:
                    if R._check(X2, N, K, 64, 256, True) is None:
                        res.append({"cfg": cfg, "skip": True})
                        continue
                    o = R.nf4_gemm_rows(X2, W, *a)
                    ts = [time_arm(lambda: R.nf4_gemm_rows(X2, W, *a), "graph") for _ in range(3)]
                    res.append({"cfg": cfg, "us": statistics.median(ts),
                                "max_diff_vs_auto": float((o.float() - ref).abs().max())})
                except Exception as e:  # noqa: BLE001
                    res.append({"cfg": cfg, "error": f"{type(e).__name__}: {str(e)[:160]}"})
                finally:
                    R._FORCED = None
            emit("SWEEP", {"shape": name, "N": N, "K": K, "M": M, "auto": auto, "results": res})
print("DONE", flush = True)
