#!/usr/bin/env python3
"""G356: stress the MoE dW kernels (per-expert and legacy) per autotune config over many routings.

For each config (BLOCK M/N/K x warps x stages 1..5) and each routing dataset (the autotune recipe's random m_sizes under
several seeds, plus edge splits: empty experts, 1-row experts, BLOCK_M +- 1), launch --reps times, synchronize, and
compare with an fp64 reference. Permute mode x (gate_up dW: X gathered), y (down dW: dY gathered) or none.
A launch that kills the HIP context is recorded by the parent (status crash, with the dataset) and the child restarts
after it. One JSON line per (config, dataset) in --out.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time


ORIG_MSTART = """    e_range = tl.arange(0, EXPERTS_POW2)
    sizes = tl.load(m_sizes_ptr + e_range, mask = e_range < NUM_EXPERTS, other = 0).to(tl.int32)
    m_start = tl.sum(tl.where(e_range < expert_idx, sizes, 0), axis = 0)
    m_size = tl.sum(tl.where(e_range == expert_idx, sizes, 0), axis = 0)
"""
SCALAR_MSTART = """    m_start = 0
    for e in range(0, expert_idx):
        m_start += tl.load(m_sizes_ptr + e).to(tl.int32)
    m_size = tl.load(m_sizes_ptr + expert_idx).to(tl.int32)
"""


def load_kernels(repo, variant = "", scratch = None):
    """The checkout's kernels package; variant scalar_mstart: a copy whose per-expert dW kernel reads its row range with
    scalar loads instead of the masked vector load + tl.sum reduction."""
    import shutil
    path = os.path.join(repo, "unsloth", "kernels", "moe", "grouped_gemm", "kernels")
    if variant:
        dst = os.path.join(scratch or os.getcwd(), f"g356_kernels_{variant}_{os.getpid()}")
        shutil.rmtree(dst, ignore_errors = True)
        shutil.copytree(path, dst)
        bw = os.path.join(dst, "backward.py")
        src = open(bw, encoding = "utf-8").read()
        if variant == "scalar_mstart":
            assert ORIG_MSTART in src, "per-expert m_start block not found"
            src = src.replace(ORIG_MSTART, SCALAR_MSTART)
        open(bw, "w", encoding = "utf-8").write(src)
        path = dst
    spec = importlib.util.spec_from_file_location("g356k", os.path.join(path, "__init__.py"),
                                                  submodule_search_locations = [path])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["g356k"] = pkg
    spec.loader.exec_module(pkg)
    import g356k.autotuning as A  # noqa
    import g356k.backward as B  # noqa
    return A, B


def datasets(torch, E, TT, n_seeds, dev, mdtype):
    out = []
    for s in range(n_seeds):
        g = torch.Generator(device = "cpu").manual_seed(100 + s)
        m = torch.randint(1, TT // E + 1, (E,), generator = g)
        m = m * (TT // int(m.sum()))
        m[0] += TT - int(m.sum())
        out.append((f"autotune_seed{s}", m))
    edges = [0, 1, 63, 64, 65, 127, 128, 129, 2, 0, 31, 33, 255, 257, 1, 0][:E]
    m = torch.tensor(edges + [0] * (E - len(edges)), dtype = torch.int64)
    m[E // 2] += TT - int(m.sum())
    out.append(("edges_mid", m))
    m = m.flip(0).clone()
    out.append(("edges_flip", m))
    m = torch.zeros(E, dtype = torch.int64)
    m[-1] = TT
    out.append(("all_last", m))
    return [(n, m.to(device = dev, dtype = mdtype)) for n, m in out]


def child(args):
    import torch
    import triton
    A, B = load_kernels(args.repo, args.variant)
    dev = os.environ.get("G356_DEV", "cuda")
    if args.knob_off:
        # Per process: buffer ops off for every launch here (the knob Triton reads at specialization and compile).
        import triton
        triton.knobs.amd.use_buffer_ops = False
    E, H, I, topk, T = args.E, args.H, args.I, args.topk, args.tokens
    TT, N, K = T * topk, 2 * I, H
    dt = torch.bfloat16
    torch.manual_seed(0)
    x_rows = T if args.permute == "x" else TT
    X = torch.randn(x_rows, K, device = dev, dtype = dt)
    dY = torch.randn(TT, N, device = dev, dtype = dt)
    gidx = torch.randperm(TT, device = dev)
    if args.permute == "none":
        gidx = torch.arange(TT, device = dev)
    gidx = gidx.to(getattr(torch, args.gdtype))
    sets = datasets(torch, E, TT, args.seeds, dev, getattr(torch, args.mdtype))
    # fp32 references (fp64 at small dims): real dims keep several (E, N, K) references resident.
    rdt = torch.float64 if E * N * K <= (1 << 24) else torch.float32
    torch.backends.cuda.matmul.allow_tf32 = False
    Xd, dYd = X.to(rdt), dY.to(rdt)
    refs = []
    for name, m in sets:
        starts = [0] + torch.cumsum(m, 0).tolist()
        r = torch.zeros(E, N, K, dtype = rdt, device = dev)
        for e in range(E):
            s, t_ = starts[e], starts[e + 1]
            if t_ == s:
                continue
            rows = torch.arange(s, t_, device = dev)
            if args.permute == "x":
                xr, dr = gidx[rows] // topk, rows
            elif args.permute == "y":
                xr, dr = rows, gidx[rows]
            else:
                xr, dr = rows, rows
            r[e] = dYd[dr].T @ Xd[xr]
        refs.append(r)
    stages = [int(s) for s in args.stages.split(",")]
    cfgs = A.get_dW_kernel_configs(num_stages = stages)
    NUM_SMS = torch.cuda.get_device_properties(0).multi_processor_count if dev == "cuda" else 4
    out = open(args.out, "a", encoding = "utf-8")

    def emit(rec):
        out.write(json.dumps(rec) + "\n")
        out.flush()

    for i in range(args.start, len(cfgs)):
        c = cfgs[i]
        d = {k: v for k, v in c.kwargs.items() if k.startswith("BLOCK")}
        d.update(num_warps = c.num_warps, num_stages = c.num_stages)
        BM, BN, BK = d["BLOCK_SIZE_M"], d["BLOCK_SIZE_N"], d["BLOCK_SIZE_K"]
        for j, (name, m) in enumerate(sets):
            emit({"kernel": args.kernel, "i": i, "j": j, "data": name, "cfg": d, "status": "started"})
            o = torch.empty(E, N, K, device = dev, dtype = dt)
            common = dict(x_ptr = X, dY_ptr = dY, dW_ptr = o, m_sizes_ptr = m, gather_indices_ptr = gidx,
                          NUM_TOKENS = T, TOPK = topk, NUM_EXPERTS = E, N = N, K = K, NUM_SMS = NUM_SMS,
                          PERMUTE_X = args.permute == "x", PERMUTE_Y = args.permute == "y", USE_TMA_LOAD_dY = False,
                          USE_TMA_LOAD_X = False, USE_TMA_STORE = False, BLOCK_SIZE_M = BM, BLOCK_SIZE_N = BN,
                          BLOCK_SIZE_K = BK, num_warps = d["num_warps"], num_stages = d["num_stages"])
            try:
                for _ in range(args.reps):
                    if args.kernel == "dW":
                        grid = (E * triton.cdiv(N, BN) * triton.cdiv(K, BK),)
                        extra = {"SCALAR_ROW_RANGE": True} if args.scalar_row_range else {}
                        B._grouped_gemm_dW_per_expert_kernel[grid](EXPERTS_POW2 = triton.next_power_of_2(E), **common,
                                                                   **extra)
                    else:
                        o.zero_()
                        B._grouped_gemm_dW_kernel[(NUM_SMS,)](**common)
                if dev == "cuda":
                    torch.cuda.synchronize()
            except Exception as e:  # noqa: BLE001
                name_e, msg = type(e).__name__, str(e)[:200]
                sticky = "illegal" in msg.lower() or "AcceleratorError" in name_e
                emit({"kernel": args.kernel, "i": i, "j": j, "data": name, "cfg": d, "status": "exception",
                      "exc": name_e, "msg": msg, "sticky": sticky})
                if sticky:
                    return 3
                break  # OutOfResources and the like: same for every dataset
            r = refs[j]
            rf = o.to(r.dtype)
            fin = bool(torch.isfinite(rf).all())
            del o
            den = float(r.norm()) or 1.0
            rel = float((rf - r).norm()) / den if fin else None
            ok = fin and rel is not None and rel < 2e-2
            emit({"kernel": args.kernel, "i": i, "j": j, "data": name, "cfg": d, "status": "ok" if ok else "bad",
                  "rel_l2": rel})
    return 0


def parent(args):
    kernels = args.kernels.split(",")
    base_cmd = [sys.executable, "-u", os.path.abspath(__file__), "--child", "--repo", args.repo, "--E", str(args.E),
                "--H", str(args.H), "--I", str(args.I), "--topk", str(args.topk), "--tokens", str(args.tokens),
                "--permute", args.permute, "--stages", args.stages, "--reps", str(args.reps), "--seeds",
                str(args.seeds), "--mdtype", args.mdtype, "--gdtype", args.gdtype, "--variant", args.variant] + (
                    ["--knob-off"] if args.knob_off else []) + (["--scalar-row-range"] if args.scalar_row_range else [])
    summary = {}
    for k in kernels:
        part = f"{args.out}.{k}.jsonl"
        start, restarts = 0, 0
        while restarts <= args.max_restarts:
            with open(f"{args.out}.{k}.log", "a", encoding = "utf-8") as log:
                rc = subprocess.run(base_cmd + ["--kernel", k, "--start", str(start), "--out", part], stdout = log,
                                    stderr = subprocess.STDOUT).returncode
            recs = []
            if os.path.exists(part):
                with open(part, encoding = "utf-8") as f:
                    recs = [json.loads(line) for line in f if line.strip()]
            done = {(r["i"], r["j"]) for r in recs if r["status"] != "started"}
            open_ = [r for r in recs if r["status"] == "started" and (r["i"], r["j"]) not in done]
            if rc == 0 and not open_:
                break
            if not recs:
                break  # the child died before its first config: nothing to attribute
            last = max(open_, key = lambda r: (r["i"], r["j"])) if open_ else max(recs, key = lambda r: r["i"])
            if open_ and rc != 3:
                with open(part, "a", encoding = "utf-8") as f:
                    f.write(json.dumps({**last, "status": "crash", "rc": rc}) + "\n")
            start = last["i"] + 1
            restarts += 1
        final = {}
        if os.path.exists(part):
            with open(part, encoding = "utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    key = (r["i"], r["j"])
                    if r["status"] != "started" or key not in final:
                        final[key] = r
        with open(args.out, "a", encoding = "utf-8") as fo:
            for key in sorted(final):
                fo.write(json.dumps(final[key]) + "\n")
        summary[k] = restarts
    print(json.dumps(summary))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--kernels", default = "dW,dWlegacy")
    ap.add_argument("--kernel")
    ap.add_argument("--child", action = "store_true")
    ap.add_argument("--start", type = int, default = 0)
    ap.add_argument("--E", type = int, default = 16)
    ap.add_argument("--H", type = int, default = 512)
    ap.add_argument("--I", type = int, default = 256)
    ap.add_argument("--topk", type = int, default = 4)
    ap.add_argument("--tokens", type = int, default = 4096)
    ap.add_argument("--permute", default = "x", choices = ["x", "y", "none"])
    ap.add_argument("--stages", default = "1,2,3,4,5")
    ap.add_argument("--reps", type = int, default = 20)
    ap.add_argument("--seeds", type = int, default = 6)
    ap.add_argument("--max-restarts", type = int, default = 300)
    ap.add_argument("--mdtype", default = "int64")
    ap.add_argument("--gdtype", default = "int64")
    ap.add_argument("--variant", default = "")
    ap.add_argument("--knob-off", action = "store_true")
    ap.add_argument("--scalar-row-range", action = "store_true", help = "the head kernel's ROCm row-range flag")
    args = ap.parse_args()
    return child(args) if args.child else parent(args)


if __name__ == "__main__":
    sys.exit(main())
