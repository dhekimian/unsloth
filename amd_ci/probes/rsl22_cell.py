#!/usr/bin/env python3
"""Cell: ROCm split-K skinny decode linear, LoRA term per split (off) vs after the reduction (on).

Loads <checkout>/unsloth/kernels/rocm_skinny_linear.py as `tree` and, from the same source, text variants:
  off      lora_in_reduce = has_lora and sk > 1 and not _HIP   (fresh main on ROCm)
  on       lora_in_reduce = has_lora and sk > 1                (after-reduction LoRA on ROCm)
  on_rn128 / on_rn64   on, reduce launch BLOCK_N 128 / 64 instead of 32
  tree_aa  a second copy of the tree (A/A)
  blas     torch.matmul + addmm (rocBLAS three-GEMM sequence; context)
Prints RESULT/HEADER JSON lines on stdout."""
import json
import math
import os
import random
import re
import shutil
import statistics
import sys
import tempfile
import importlib.util

import torch

CK = sys.argv[1]
SRC_PATH = os.path.join(CK, "unsloth", "kernels", "rocm_skinny_linear.py")
RB_PATH = os.path.join(CK, "unsloth", "rocm_build.py")
LINE = re.compile(r"lora_in_reduce = has_lora and sk > 1(?: and not _HIP)?\n")
RN = "reduce_n = 32 if lora_in_reduce else 128"


def emit(tag, obj):
    print(tag + " " + json.dumps(obj), flush = True)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


src = open(SRC_PATH, encoding = "utf-8").read()
tree_on = "lora_in_reduce = has_lora and sk > 1\n" in src
tmp = tempfile.mkdtemp(prefix = "rsl22_")
os.makedirs(os.path.join(tmp, "unsloth", "kernels"))
shutil.copy(RB_PATH, os.path.join(tmp, "unsloth", "rocm_build.py"))


def variant(name, text):
    p = os.path.join(tmp, "unsloth", "kernels", f"v_{name}.py")
    open(p, "w", encoding = "utf-8").write(text)
    return load(p, f"rsl_{name}")


assert len(LINE.findall(src)) == 1 and src.count(RN) == 1, "source shape changed"
off_src = LINE.sub("lora_in_reduce = has_lora and sk > 1 and not _HIP\n", src)
on_src = LINE.sub("lora_in_reduce = has_lora and sk > 1\n", src)
mods = {
    "tree": load(SRC_PATH, "rsl_tree"),
    "tree_aa": variant("tree_aa", src),
    "off": variant("off", off_src),
    "on": variant("on", on_src),
    "on_rn128": variant("on_rn128", on_src.replace(RN, "reduce_n = 128")),
    "on_rn64": variant("on_rn64", on_src.replace(RN, "reduce_n = 64 if lora_in_reduce else 128")),
}
import triton  # noqa: E402

dev = torch.device("cuda")
emit("HEADER", {
    "torch": torch.__version__, "hip": torch.version.hip, "triton": triton.__version__,
    "arch": torch.cuda.get_device_properties(0).gcnArchName, "name": torch.cuda.get_device_name(0),
    "tree_file": mods["tree"].__file__, "tree_after_reduce_on_hip": tree_on,
    "module_HIP": bool(mods["tree"]._HIP), "triton_loaded": mods["tree"].triton is not None,
    "supported": bool(mods["tree"].skinny_linear_supported(dev)),
})

# ---------- (a) numerics edge cases of #19228, ROCm schedule (K = 512 splits in two) ----------
for dt in (torch.bfloat16, torch.float16):
    for vn in ("tree", "off", "on"):
        m = mods[vn]
        N, K = 100, 512
        cfg = m.pick_config(N, K)
        X = torch.ones(4, K, dtype = dt, device = dev)
        A = torch.zeros(16, K, dtype = dt, device = dev)
        B = torch.zeros(N, 16, dtype = dt, device = dev)
        B[:, 0] = 1
        W = torch.zeros(N, K, dtype = dt, device = dev)
        W[:, : K // 2], W[:, K // 2 :] = 2**15, -(2**15)
        A[0, 0] = 2**-8
        y1 = m.skinny_linear(X, W, A, B, 1.0).float()
        W.zero_()
        W[:, 0] = 1
        A[0, : K // 2], A[0, K // 2 :] = 2, -2
        y2 = m.skinny_linear(X, W, A, B, 2.0**120).float()
        emit("EDGE", {
            "variant": vn, "dtype": str(dt), "split": cfg[3],
            "cancel_ok": bool((y1 == 2**-8).all()), "cancel_vals": sorted(set(y1.flatten().tolist()))[:4],
            "overflow_ok": bool((y2 == 1).all()), "overflow_nan": int(torch.isnan(y2).sum()),
            "overflow_vals": [v if math.isfinite(v) else str(v) for v in sorted(set(y2.flatten().tolist()))[:4]],
        })

# ---------- accuracy vs fp64 on Qwen3-0.6B shapes, normal and outlier activations ----------
PROJ = [("q", 2048, 1024), ("k", 1024, 1024), ("v", 1024, 1024), ("o", 1024, 2048),
        ("gate", 3072, 1024), ("up", 3072, 1024), ("down", 1024, 3072)]
for dt in (torch.bfloat16, torch.float16):
    for name, N, K in PROJ:
        for M in (1, 8):
            for R in (16, 64):
                for kind in ("randn", "outlier"):
                    g = torch.Generator(device = dev).manual_seed(N + K + M + R)
                    X = torch.randn(M, K, device = dev, generator = g)
                    if kind == "outlier":
                        X[:, :4] = 300.0  # massive-activation channels
                    X = X.to(dt)
                    W = (torch.randn(N, K, device = dev, generator = g) * 0.02).to(dt)
                    A = (torch.randn(R, K, device = dev, generator = g) * 0.03).to(dt)
                    B = (torch.randn(N, R, device = dev, generator = g) * 0.01).to(dt)
                    s = 2.0
                    ref = X.double() @ W.double().t() + s * (X.double() @ A.double().t()) @ B.double().t()
                    lora_ref = s * (X.double() @ A.double().t()) @ B.double().t()
                    den = ref.abs().mean()
                    row = {"dtype": str(dt), "proj": name, "M": M, "R": R, "kind": kind,
                           "split": mods["tree"].pick_config(N, K)[3]}
                    outs = {}
                    for vn in ("off", "on", "tree"):
                        y = mods[vn].skinny_linear(X, W, A, B, s)
                        outs[vn] = y
                        row["err_" + vn] = ((y.double() - ref).abs().mean() / den).item()
                    seq = torch.matmul(X, W.t())
                    seq.addmm_(torch.mm(X, A.t()), B.t(), alpha = s)
                    row["err_blas"] = ((seq.double() - ref).abs().mean() / den).item()
                    row["off_vs_on_ndiff"] = int((outs["off"] != outs["on"]).sum())
                    # LoRA-term error alone, unrounded fp32 path: (out - base fp64) vs lora fp64
                    row["lora_rel_mag"] = (lora_ref.abs().mean() / den).item()
                    row["det_on"] = bool(torch.equal(outs["on"], mods["on"].skinny_linear(X, W, A, B, s)))
                    emit("ACC", row)

# ---------- (b) decode-step timing: 28 layers x 7 projections, HIP graph replay ----------
L = 28
torch.manual_seed(0)
Ws = [[(torch.randn(N, K, device = dev) * 0.02).bfloat16() for (_, N, K) in PROJ] for _ in range(L)]
dt = torch.bfloat16
ROUNDS = int(os.environ.get("RSL_ROUNDS", "7"))
REPS = int(os.environ.get("RSL_REPS", "30"))
TV = ["tree", "tree_aa", "off", "on", "on_rn128", "on_rn64", "blas"]


def make_step(vn, M, R, AB, projs):
    Xs = {K: torch.randn(M, K, device = dev).to(dt) for K in (1024, 2048, 3072)}
    outs = [torch.empty(M, N, device = dev, dtype = dt) for (_, N, _) in PROJ]

    def step():
        for l in range(L):
            for p in projs:
                _, N, K = PROJ[p]
                A, B = AB[l][p]
                if vn == "blas":
                    torch.matmul(Xs[K], Ws[l][p].t(), out = outs[p])
                    outs[p].addmm_(torch.mm(Xs[K], A.t()), B.t(), alpha = 2.0)
                else:
                    mods[vn].skinny_linear(Xs[K], Ws[l][p], A, B, 2.0, out = outs[p])
    return step


def graph_of(step):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            step()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    torch.cuda.synchronize()
    return g


def time_graph(g):
    for _ in range(3):
        g.replay()
    a, b = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
    torch.cuda.synchronize()
    a.record()
    for _ in range(REPS):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / REPS * 1000.0  # us per decode step


def adapters(R):
    torch.manual_seed(R)
    return [[((torch.randn(R, K, device = dev) * 0.03).to(dt), (torch.randn(N, R, device = dev) * 0.01).to(dt))
             for (_, N, K) in PROJ] for _ in range(L)]


rng = random.Random(0)
for R in (16, 32, 64):
    AB = adapters(R)
    for M in range(1, 9):
        graphs = {vn: graph_of(make_step(vn, M, R, AB, range(7))) for vn in TV}
        samples = {vn: [] for vn in TV}
        for _ in range(ROUNDS):
            order = TV[:]
            rng.shuffle(order)
            for vn in order:
                samples[vn].append(time_graph(graphs[vn]))
        emit("STEP", {"M": M, "R": R, "samples": samples,
                      "median": {vn: statistics.median(v) for vn, v in samples.items()}})
        del graphs
        torch.cuda.synchronize()
    del AB
# per-projection breakdown (28 layers of one projection)
for R in (32,):
    AB = adapters(R)
    for M in (1, 8):
        for p in range(7):
            vs = ["off", "on", "on_rn128", "on_rn64", "tree_aa", "tree"]
            graphs = {vn: graph_of(make_step(vn, M, R, AB, [p])) for vn in vs}
            samples = {vn: [] for vn in vs}
            for _ in range(5):
                order = vs[:]
                rng.shuffle(order)
                for vn in order:
                    samples[vn].append(time_graph(graphs[vn]))
            emit("PROJ", {"M": M, "R": R, "proj": PROJ[p][0], "samples": samples,
                          "median": {vn: statistics.median(v) for vn, v in samples.items()}})
            del graphs
# eager context: M = 1 / 8, r = 32, whole step, no graph
AB = adapters(32)
for M in (1, 8):
    vs = ["off", "on", "blas"]
    steps = {vn: make_step(vn, M, 32, AB, range(7)) for vn in vs}
    for vn in vs:
        steps[vn]()
    samples = {vn: [] for vn in vs}
    for _ in range(5):
        for vn in vs:
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
            a.record()
            for _ in range(10):
                steps[vn]()
            b.record()
            torch.cuda.synchronize()
            samples[vn].append(a.elapsed_time(b) / 10 * 1000.0)
    emit("EAGER", {"M": M, "R": 32, "samples": samples, "median": {vn: statistics.median(v) for vn, v in samples.items()}})
shutil.rmtree(tmp, ignore_errors = True)
print("DONE", flush = True)
