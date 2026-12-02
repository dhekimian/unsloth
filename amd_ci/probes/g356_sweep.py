#!/usr/bin/env python3
"""G356: launch every autotune config of the unsloth MoE grouped GEMM kernels (fwd / dX / dW per-expert / dW legacy)
on the exact inputs _run_moe_autotuning_on builds, one config at a time, synchronizing after each.

Every operand sits inside a larger buffer: float guards are NaN (an unmasked read past an operand shows as NaN in the
output), output guards hold a sentinel that must survive (an out-of-bounds write). Each result is compared with an
fp64 reference. A launch that kills the context (illegal address) is recorded by the parent, which restarts the child
after that config. Results: one JSON line per config in --out (append).

Usage: g356_sweep.py --repo <unsloth checkout> --out res.jsonl --kernels fwd,dX,dW,dWlegacy [--E 16 --H 512 --I 256]
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time

PAD = 1 << 20
SENT = 12345.0


def load_kernels(repo):
    path = os.path.join(repo, "unsloth", "kernels", "moe", "grouped_gemm", "kernels")
    spec = importlib.util.spec_from_file_location("g356k", os.path.join(path, "__init__.py"),
                                                  submodule_search_locations = [path])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["g356k"] = pkg
    spec.loader.exec_module(pkg)
    import g356k.autotuning as A  # noqa
    import g356k.backward as B  # noqa
    import g356k.forward as F  # noqa
    return A, B, F


def cfg_list(A, kernel, stages = None):
    kw = {} if not stages else {"num_stages": [int(s) for s in stages.split(",")]}
    if kernel == "fwd":
        return A.get_forward_configs(**kw)
    if kernel == "dX":
        return A.get_dX_kernel_configs(**kw)
    return A.get_dW_kernel_configs(**kw)


def cfg_dict(c):
    d = {k: v for k, v in c.kwargs.items() if k.startswith("BLOCK")}
    d.update(num_warps = c.num_warps, num_stages = c.num_stages)
    return d


def child(args):
    import torch
    import triton
    A, B, F = load_kernels(args.repo)
    dev = "cuda"
    E, H, I, topk = args.E, args.H, args.I, args.topk
    T = args.tokens
    TT = T * topk
    dt = torch.bfloat16
    g = torch.Generator(device = dev).manual_seed(0)

    def guarded(data, fill):
        n = data.numel()
        buf = torch.full((n + 2 * PAD,), fill, device = dev, dtype = data.dtype)
        t = buf[PAD:PAD + n].view(data.shape)
        t.copy_(data)
        return buf, t

    # The autotune inputs (autotune_cache._run_moe_autotuning_on), seeded.
    torch.manual_seed(0)
    x0 = torch.randn(T, H, device = dev, dtype = dt)
    w0 = torch.randn(E, 2 * I, H, device = dev, dtype = dt)
    m_sizes = torch.randint(1, TT // E + 1, (E,), device = dev)
    m_sizes = m_sizes * (TT // m_sizes.sum().item())
    diff = TT - m_sizes.sum().item()
    if diff != 0:
        m_sizes[0] += diff
    gidx = torch.arange(TT, device = dev)
    torch.randperm(TT, out = gidx)
    dy0 = torch.randn(TT, 2 * I, device = dev, dtype = dt)
    if args.m_mode == "uneven":
        m_sizes = torch.zeros(E, dtype = torch.int64, device = dev)
        m_sizes[0] = TT - (E - 1)
        m_sizes[1:] = 1
    xb, X = guarded(x0, float("nan"))
    wb, W = guarded(w0.view(E * 2 * I, H), float("nan"))
    dyb, dY = guarded(dy0, float("nan"))
    N, K = 2 * I, H
    NUM_SMS = torch.cuda.get_device_properties(0).multi_processor_count

    # fp64 references
    ms = m_sizes.tolist()
    starts = [0]
    for m in ms:
        starts.append(starts[-1] + m)
    Xd, Wd, dYd = x0.double(), w0.double(), dy0.double()
    tok = gidx // topk
    ref = {}
    yr = torch.empty(TT, N, dtype = torch.float64, device = dev)
    dxr = torch.zeros(TT, K, dtype = torch.float64, device = dev)
    dwr = torch.zeros(E, N, K, dtype = torch.float64, device = dev)
    for e in range(E):
        s, t_ = starts[e], starts[e + 1]
        if t_ == s:
            continue
        rows = slice(s, t_)
        yr[rows] = Xd[tok[rows]] @ Wd[e].T
        dxr[gidx[rows]] = dYd[rows] @ Wd[e]
        dwr[e] = dYd[rows].T @ Xd[tok[rows]]
    ref = {"fwd": yr, "dX": dxr, "dW": dwr, "dWlegacy": dwr}

    kernel = args.kernel
    cfgs = cfg_list(A, kernel, args.stages)
    out = open(args.out, "a", encoding = "utf-8")

    def emit(rec):
        out.write(json.dumps(rec) + "\n")
        out.flush()

    for i in range(args.start, len(cfgs)):
        c = cfgs[i]
        d = cfg_dict(c)
        BM, BN, BK = d["BLOCK_SIZE_M"], d["BLOCK_SIZE_N"], d["BLOCK_SIZE_K"]
        emit({"kernel": kernel, "i": i, "cfg": d, "status": "started"})
        meta = dict(BLOCK_SIZE_M = BM, BLOCK_SIZE_N = BN, BLOCK_SIZE_K = BK, num_warps = d["num_warps"],
                    num_stages = d["num_stages"])
        t0 = time.time()
        try:
            if kernel == "fwd":
                yb = torch.full((TT * N + 2 * PAD,), SENT, device = dev, dtype = dt)
                y = yb[PAD:PAD + TT * N].view(TT, N)
                F._grouped_gemm_forward_kernel[(NUM_SMS,)](
                    x_ptr = X, w_ptr = W, y_ptr = y, m_sizes_ptr = m_sizes, gather_indices_ptr = gidx,
                    topk_weights_ptr = None, NUM_EXPERTS = E, NUM_TOKENS = T, TOPK = topk, N = N, K = K,
                    NUM_SMS = NUM_SMS, PERMUTE_X = True, PERMUTE_Y = False, FUSE_MUL_POST = False, FLATTEN = bool(args.flatten),
                    USE_TMA_LOAD_W = False, USE_TMA_LOAD_X = False, USE_TMA_STORE = False, **meta)
                res, gbuf, n = y, yb, TT * N
            elif kernel == "dX":
                ob = torch.full((TT * K + 2 * PAD,), SENT, device = dev, dtype = dt)
                o = ob[PAD:PAD + TT * K].view(TT, K)
                o.zero_()
                B._grouped_gemm_dX_kernel[(NUM_SMS,)](
                    dY_ptr = dY, w_ptr = W, dX_ptr = o, gather_indices_ptr = gidx, m_sizes_ptr = m_sizes,
                    NUM_EXPERTS = E, NUM_TOKENS = T, TOPK = topk, N = N, K = K, NUM_SMS = NUM_SMS,
                    PERMUTE_X = True, PERMUTE_Y = False, USE_TMA_LOAD_W = False, USE_TMA_LOAD_dY = False,
                    USE_TMA_STORE = False, FLATTEN = bool(args.flatten), **meta)
                res, gbuf, n = o, ob, TT * K
            else:
                ob = torch.full((E * N * K + 2 * PAD,), SENT, device = dev, dtype = dt)
                o = ob[PAD:PAD + E * N * K].view(E, N, K)
                common = dict(x_ptr = X, dY_ptr = dY, dW_ptr = o, m_sizes_ptr = m_sizes, gather_indices_ptr = gidx,
                              NUM_TOKENS = T, TOPK = topk, NUM_EXPERTS = E, N = N, K = K, NUM_SMS = NUM_SMS,
                              PERMUTE_X = True, PERMUTE_Y = False, USE_TMA_LOAD_dY = False, USE_TMA_LOAD_X = False,
                              USE_TMA_STORE = False)
                if kernel == "dW":
                    grid = (E * triton.cdiv(N, BN) * triton.cdiv(K, BK),)
                    B._grouped_gemm_dW_per_expert_kernel[grid](EXPERTS_POW2 = triton.next_power_of_2(E), **common,
                                                               **meta)
                else:
                    o.zero_()
                    B._grouped_gemm_dW_kernel[(NUM_SMS,)](**common, **meta)
                res, gbuf, n = o, ob, E * N * K
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            name = type(e).__name__
            msg = str(e)[:300]
            sticky = "illegal" in msg.lower() or "AcceleratorError" in name or "hipError" in msg
            emit({"kernel": kernel, "i": i, "cfg": d, "status": "exception", "exc": name, "msg": msg,
                  "sticky": sticky})
            if sticky:
                return 3
            continue
        r = ref[kernel]
        rf = res.double()
        nan = bool(torch.isnan(rf).any())
        guard_ok = bool((gbuf[:PAD] == SENT).all()) and bool((gbuf[PAD + n:] == SENT).all())
        rel = float(((rf - r).norm() / r.norm()).item()) if not nan else None
        ok = (not nan) and guard_ok and rel is not None and rel < 2e-2
        emit({"kernel": kernel, "i": i, "cfg": d, "status": "ok" if ok else "bad", "nan": nan, "guard_ok": guard_ok,
              "rel_l2": rel, "s": round(time.time() - t0, 2)})
        del res, gbuf
    return 0


def parent(args):
    kernels = args.kernels.split(",")
    procs = {}
    for k in kernels:
        procs[k] = {"start": 0, "restarts": 0, "p": None}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok = True)
    base_cmd = [sys.executable, "-u", os.path.abspath(__file__), "--child", "--repo", args.repo, "--E", str(args.E),
                "--H", str(args.H), "--I", str(args.I), "--topk", str(args.topk), "--tokens", str(args.tokens),
                "--m-mode", args.m_mode, "--flatten", str(args.flatten)] + (["--stages", args.stages] if args.stages else [])
    logs = {}

    def launch(k):
        st = procs[k]
        part = f"{args.out}.{k}.jsonl"
        log = open(f"{args.out}.{k}.log", "a", encoding = "utf-8")
        logs[k] = log
        st["p"] = subprocess.Popen(base_cmd + ["--kernel", k, "--start", str(st["start"]), "--out", part],
                                   stdout = log, stderr = subprocess.STDOUT)

    pending = list(kernels)
    running = []
    while pending or running:
        while pending and len(running) < args.parallel:
            k = pending.pop(0)
            launch(k)
            running.append(k)
        time.sleep(1)
        for k in list(running):
            st = procs[k]
            rc = st["p"].poll()
            if rc is None:
                continue
            running.remove(k)
            part = f"{args.out}.{k}.jsonl"
            recs = []
            if os.path.exists(part):
                with open(part, encoding = "utf-8") as f:
                    recs = [json.loads(line) for line in f if line.strip()]
            done = {r["i"] for r in recs if r["status"] != "started"}
            started = [r for r in recs if r["status"] == "started" and r["i"] not in done]
            if rc == 0 and not started:
                continue
            if started:
                last = max(started, key = lambda r: r["i"])
                if rc != 3:
                    with open(part, "a", encoding = "utf-8") as f:
                        f.write(json.dumps({"kernel": k, "i": last["i"], "cfg": last["cfg"], "status": "crash",
                                            "rc": rc}) + "\n")
                nxt = last["i"] + 1
            else:
                nxt = max([r["i"] for r in recs], default = -1) + 1
            st["restarts"] += 1
            if st["restarts"] > args.max_restarts:
                continue
            st["start"] = nxt
            pending.insert(0, k)
    # merge
    summary = {}
    with open(args.out, "w", encoding = "utf-8") as fo:
        for k in kernels:
            part = f"{args.out}.{k}.jsonl"
            final = {}
            if os.path.exists(part):
                with open(part, encoding = "utf-8") as f:
                    for line in f:
                        if line.strip():
                            r = json.loads(line)
                            if r["status"] != "started" or r["i"] not in final:
                                final[r["i"]] = r
            for i in sorted(final):
                fo.write(json.dumps(final[i]) + "\n")
            cnt = {}
            for r in final.values():
                cnt[r["status"]] = cnt.get(r["status"], 0) + 1
            summary[k] = {"counts": cnt, "restarts": procs[k]["restarts"]}
    print(json.dumps(summary))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--kernels", default = "fwd,dX,dW,dWlegacy")
    ap.add_argument("--kernel")
    ap.add_argument("--child", action = "store_true")
    ap.add_argument("--start", type = int, default = 0)
    ap.add_argument("--E", type = int, default = 16)
    ap.add_argument("--H", type = int, default = 512)
    ap.add_argument("--I", type = int, default = 256)
    ap.add_argument("--topk", type = int, default = 4)
    ap.add_argument("--tokens", type = int, default = 4096)
    ap.add_argument("--m-mode", default = "autotune")
    ap.add_argument("--flatten", type = int, default = 1)
    ap.add_argument("--stages", default = "")
    ap.add_argument("--parallel", type = int, default = 4)
    ap.add_argument("--max-restarts", type = int, default = 200)
    args = ap.parse_args()
    return child(args) if args.child else parent(args)


if __name__ == "__main__":
    sys.exit(main())
