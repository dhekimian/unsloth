#!/usr/bin/env python3
"""G404 worker: run MoE grouped GEMM configs from a job list on one GPU and check each against fp64. Observes only.

--jobs FILE: JSON list of jobs; --start I: first job index; --out FILE.jsonl: one {"i", "event": "start"} line before a
job and one result line after it, appended and flushed, so a parent that sees a start without a result knows which job
took the process down. Exit 0 = list finished; 43 = a launch raised (the HIP context may be dead); 42 = a job
corrupted the inputs or the fp64 reference (the next job needs a fresh process).

Job: {"kernel": "dW_pe" | "dW_legacy" | "dW_launcher" | "fwd" | "dX", "shape": "E,H,I,topk", "gemm": "gate_up" |
"down", "dtype": "bf16" | "fp32", "tile": [M, N, K, stages, warps], "checks": C, "burst": B, "checks2": C2,
"tokens": T}. gate_up: permute_x (X gathered by token), N 2I, K H; down: permute_y (dY gathered), N H, K I.
dW_pe / dW_legacy launch the raw Triton kernel (no launcher clamp or refit), so a config is measured as the autotuner
would launch it; dW_launcher goes through _grouped_gemm_dW_impl (the state's launcher). fwd / dX use the launchers.
"""
import argparse
import json
import os
import sys
import time
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required = True)
    ap.add_argument("--start", type = int, default = 0)
    ap.add_argument("--out", required = True)
    args = ap.parse_args()
    jobs = json.load(open(args.jobs, encoding = "utf-8"))
    fh = open(args.out, "a", encoding = "utf-8")

    def emit(rec):
        fh.write(json.dumps(rec, default = str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())

    try:
        import unsloth  # noqa: F401
        import torch
        import triton
        from unsloth.kernels.moe.grouped_gemm import interface as gi
        from unsloth.kernels.moe.grouped_gemm.kernels import backward as kb
    except Exception as e:  # noqa: BLE001
        emit({"i": args.start, "event": "import_error", "error": repr(e)[:800], "tb": traceback.format_exc()[-2000:]})
        return 2
    props = torch.cuda.get_device_properties(0)
    env = {"torch": torch.__version__, "hip": torch.version.hip, "triton": triton.__version__,
           "arch": getattr(props, "gcnArchName", None), "unsloth": unsloth.__file__, "pid": os.getpid()}
    emit({"i": args.start, "event": "env", "env": env})
    dev = "cuda"
    problems = {}

    def problem(shape, gemm, dtype, tokens):
        key = (shape, gemm, dtype, tokens)
        if key in problems:
            return problems[key]
        problems.clear()
        torch.cuda.empty_cache()
        E, H, I, topk = (int(v) for v in shape.split(","))
        N, K = (2 * I, H) if gemm == "gate_up" else (H, I)
        dt = torch.bfloat16 if dtype == "bf16" else torch.float32
        T, TT = tokens, tokens * topk
        g = torch.Generator(device = dev).manual_seed(1)
        idx = torch.randint(0, E, (T, topk), device = dev, generator = g)
        flat = idx.view(-1)
        gather = torch.argsort(flat, stable = True).to(torch.int32)
        m_sizes = torch.bincount(flat, minlength = E).to(torch.int32)
        starts = [0] + torch.cumsum(m_sizes, 0).tolist()
        p = {"E": E, "H": H, "I": I, "topk": topk, "N": N, "K": K, "T": T, "TT": TT, "dt": dt, "gemm": gemm,
             "gather": gather, "m_sizes": m_sizes}
        # gate_up: X is the token-order hidden state (T, K) gathered by token; down: X is the expert-order (TT, K)
        # activation and dY (TT, N) is read through the gather (token-major rows).
        X = (torch.randn(T if gemm == "gate_up" else TT, K, device = dev, generator = g) / K ** 0.25).to(dt)
        W = (torch.randn(E, N, K, device = dev, generator = g) / K ** 0.25).to(dt)
        dY = torch.randn(TT, N, device = dev, generator = g).to(dt)
        Xd, Wd, dYd = X.double(), W.double(), dY.double()
        gl = gather.long()
        ref_dW = torch.zeros(E, N, K, dtype = torch.float64, device = dev)
        for e in range(E):
            s, t_ = starts[e], starts[e + 1]
            if t_ > s:
                if gemm == "gate_up":
                    ref_dW[e] = dYd[s:t_].T @ Xd[gl[s:t_] // topk]
                else:
                    ref_dW[e] = dYd[gl[s:t_]].T @ Xd[s:t_]
        p.update(X = X, W = W, dY = dY, ref = {"dW": ref_dW})
        if gemm == "gate_up":
            tok = gl // topk
            ref_f = torch.empty(TT, N, dtype = torch.float64, device = dev)
            ref_x = torch.zeros(TT, K, dtype = torch.float64, device = dev)
            for e in range(E):
                s, t_ = starts[e], starts[e + 1]
                if t_ > s:
                    ref_f[s:t_] = Xd[tok[s:t_]] @ Wd[e].T
                    ref_x[gl[s:t_]] = dYd[s:t_] @ Wd[e]
            p["ref"].update(fwd = ref_f, dX = ref_x)
        del Xd, Wd, dYd
        p["ref_norm"] = {k: float(v.norm().item()) for k, v in p["ref"].items()}
        p["finger"] = fingerprint(p)
        problems[key] = p
        return p

    def fingerprint(p):
        out = {}
        for k in ("X", "W", "dY", "gather", "m_sizes"):
            v = p[k]
            out[k] = (float(v.double().sum().item()), float(v.double().abs().sum().item()))
        for k, v in p["ref"].items():
            out["ref_" + k] = float(v.sum().item())
        return out

    def run_job(job, rec):
        p = problem(job["shape"], job["gemm"], job["dtype"], job.get("tokens", 4096))
        M_, N_, K_, st, w = job["tile"]
        kind = job["kernel"]
        X, dY, W, gather, m_sizes = p["X"], p["dY"], p["W"], p["gather"], p["m_sizes"]
        E, N, K, topk = p["E"], p["N"], p["K"], p["topk"]
        px, py = p["gemm"] == "gate_up", p["gemm"] == "down"
        rec.update(N = N, K = K, permute_x = px, permute_y = py)
        # Mirror what this state's launcher passes the per-expert kernel on ROCm (#20790: SCALAR_ROW_RANGE).
        scalar_range = (kind == "dW_pe" and gi.is_rocm_torch(torch)
                        and "SCALAR_ROW_RANGE" in kb._grouped_gemm_dW_per_expert_kernel.arg_names)
        rec["scalar_range"] = scalar_range
        compiled = {}

        def launch():
            if kind in ("dW_pe", "dW_legacy"):
                pe = kind == "dW_pe"
                dW = (torch.empty if pe else torch.zeros)((E, N, K), device = dev, dtype = X.dtype)
                ka = dict(x_ptr = X, dY_ptr = dY, dW_ptr = dW, m_sizes_ptr = m_sizes, gather_indices_ptr = gather,
                          NUM_TOKENS = p["T"], TOPK = topk, NUM_EXPERTS = E, N = N, K = K,
                          NUM_SMS = props.multi_processor_count, BLOCK_SIZE_N = N_, BLOCK_SIZE_K = K_,
                          BLOCK_SIZE_M = M_, PERMUTE_X = px, PERMUTE_Y = py, USE_TMA_LOAD_dY = False,
                          USE_TMA_LOAD_X = False, USE_TMA_STORE = False, num_warps = w, num_stages = st)
                if pe:
                    ka["EXPERTS_POW2"] = triton.next_power_of_2(E)
                    if scalar_range:
                        ka["SCALAR_ROW_RANGE"] = True
                    grid = (E * triton.cdiv(N, N_) * triton.cdiv(K, K_),)
                    ck = kb._grouped_gemm_dW_per_expert_kernel[grid](**ka, enable_fp_fusion = True)
                else:
                    ck = kb._grouped_gemm_dW_kernel[(props.multi_processor_count,)](**ka, enable_fp_fusion = True)
                if not compiled:
                    compiled["k"] = ck
                return dW
            kw = dict(BLOCK_SIZE_M = M_, BLOCK_SIZE_N = N_, BLOCK_SIZE_K = K_, num_warps = w, num_stages = st)
            if kind == "dW_launcher":
                return gi._grouped_gemm_dW_impl(X, dY, m_sizes, gather, topk, permute_x = px, permute_y = py, **kw)
            if kind == "fwd":
                return gi._grouped_gemm_forward_impl(X, W, topk, m_sizes, gather, permute_x = True, **kw)
            return gi._grouped_gemm_dX_impl(dY, W, gather, m_sizes, topk, permute_x = True, **kw)

        ref_kind = "dW" if kind.startswith("dW") else kind
        ref, rn = p["ref"][ref_kind], p["ref_norm"][ref_kind]
        thr = 1e-2 if job["dtype"] == "bf16" else 1e-4
        rels, bad = [], None

        def check(o, tag, i):
            nonlocal bad
            if ref_kind == "dX" and o.numel() == ref.numel():
                o = o.view(ref.shape)
            # Chunked along dim 0 so the real-dims dW (E128: 3.2 GB in fp64) is never held twice in fp64.
            step = max(1, (1 << 25) // max(1, ref[0].numel()))
            sq = 0.0
            for c0 in range(0, ref.shape[0], step):
                sq += float((o[c0:c0 + step].double() - ref[c0:c0 + step]).pow(2).sum().item())
            r = sq ** 0.5 / rn
            rels.append(r)
            if (r != r or r > thr) and bad is None:
                bad = f"{tag}{i}"
                if ref_kind == "dW" and ref.numel() <= (1 << 26):
                    a = o.double()
                    diff = a - ref
                    # Where the error sits: per (expert, n tile, k tile) relative error of the first bad launch.
                    tn, tk = N // N_ if N % N_ == 0 else None, K // K_ if K % K_ == 0 else None
                    info = {"zeros_frac": float((a == 0).double().mean().item()),
                            "nonfinite": int((~torch.isfinite(a)).sum().item())}
                    if tn and tk:
                        d = diff.view(E, tn, N_, tk, K_).pow(2).sum(dim = (2, 4)).sqrt()
                        rr = ref.view(E, tn, N_, tk, K_).pow(2).sum(dim = (2, 4)).sqrt().clamp_min(1e-30)
                        t = d / rr
                        badt = (t > thr) | ~torch.isfinite(t)
                        info["bad_tiles"] = int(badt.sum().item())
                        info["tiles"] = int(t.numel())
                        info["bad_experts"] = sorted(set(int(x) for x in badt.nonzero()[:, 0].tolist()))[:32]
                        nz = badt.nonzero()[:12].tolist()
                        info["first_bad"] = [[e, n, k, float(t[e, n, k]),
                                              float((a.view(E, tn, N_, tk, K_)[e, n, :, k, :].norm()
                                                     / rr[e, n, k]).item())] for e, n, k in nz]
                    rec["bad_info"] = info
            return r

        t0 = time.time()
        o = launch()
        torch.cuda.synchronize()
        rec["first_s"] = round(time.time() - t0, 2)
        if compiled:
            ck = compiled["k"]
            md = getattr(ck, "metadata", None)
            rec["shared"] = getattr(md, "shared", None)
            rec["n_regs"] = getattr(ck, "n_regs", None)
            rec["n_spills"] = getattr(ck, "n_spills", None)
        check(o, "c", 0)
        for i in range(1, job.get("checks", 30)):
            o = launch()
            torch.cuda.synchronize()
            check(o, "c", i)
        for _ in range(job.get("burst", 0)):
            o = launch()
        torch.cuda.synchronize()
        for i in range(job.get("checks2", 0)):
            o = launch()
            torch.cuda.synchronize()
            check(o, "b", i)
        rec.update(n_checked = len(rels), max_rel = max(rels), first_rel = rels[0], bad = bad,
                   n_bad = sum(1 for r in rels if r != r or r > thr), thr = thr)
        rec["status"] = "bad" if bad is not None else "ok"
        if fingerprint(p) != p["finger"]:
            rec["inputs_corrupted"] = True

    for i in range(args.start, len(jobs)):
        job = jobs[i]
        emit({"i": i, "event": "start", "t": time.time()})
        rec = {"i": i, "event": "result", "job": job}
        rc = None
        try:
            run_job(job, rec)
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {e}"
            rec["error"] = msg[:600]
            oor = "OutOfResources" in type(e).__name__ or "out of resource" in msg.lower()
            rec["status"] = "oor" if oor else "error"
            if not oor:
                rec["tb"] = traceback.format_exc()[-1500:]
                rc = 43
        if rec.get("inputs_corrupted"):
            rc = rc or 42
        emit(rec)
        if rc:
            return rc
        if rec["status"] == "oor":
            torch.cuda.empty_cache()
    emit({"i": len(jobs), "event": "finished"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
