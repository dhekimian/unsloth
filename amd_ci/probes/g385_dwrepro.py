#!/usr/bin/env python3
"""G385: replay a sequence of MoE grouped GEMM launches on gfx1151 and check every output against fp64.

--steps "kind:M,N,K,stages,warps:reps[:bench];..." runs each step in order on one (E, H, I, topk) problem at one GEMM;
every checked launch records rel L2 vs fp64 and the first bad launch (rel L2 > 1e-2, non-finite, or an exception) is
kept. ":bench" adds a do_bench (many unchecked launches) before the step's checked launches. JSON to --out.
"""
import argparse
import json
import sys
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--shape", default = "16,512,256,4")
    ap.add_argument("--gemm", default = "gate_up", choices = ["gate_up", "down"])
    ap.add_argument("--tokens", type = int, default = 4096)
    ap.add_argument("--steps", required = True)
    args = ap.parse_args()
    res = {"args": vars(args), "phase": "import", "steps": []}

    def dump():
        with open(args.out, "w", encoding = "utf-8") as fh:
            json.dump(res, fh, indent = 2, default = str)

    dump()
    try:
        import os

        import unsloth  # noqa: F401
        import torch
        import triton
        from unsloth.kernels.moe.grouped_gemm import interface as gi

        props = torch.cuda.get_device_properties(0)
        res["env"] = {"torch": torch.__version__, "hip": torch.version.hip, "triton": triton.__version__,
                      "arch": getattr(props, "gcnArchName", None), "unsloth": unsloth.__file__,
                      "AMD_SERIALIZE_KERNEL": os.environ.get("AMD_SERIALIZE_KERNEL")}
        E, H, I, topk = (int(v) for v in args.shape.split(","))
        N, K = (2 * I, H) if args.gemm == "gate_up" else (H, I)
        bf16, dev = torch.bfloat16, "cuda"
        T = args.tokens
        TT = T * topk
        g = torch.Generator(device = dev).manual_seed(1)
        idx = torch.randint(0, E, (T, topk), device = dev, generator = g)
        flat = idx.view(-1)
        gather = torch.argsort(flat, stable = True).to(torch.int32)
        m_sizes = torch.bincount(flat, minlength = E).to(torch.int32)
        tok = gather.long() // topk
        starts = [0] + torch.cumsum(m_sizes, 0).tolist()
        X = (torch.randn(T, K, device = dev, generator = g) / K ** 0.25).to(bf16)
        W = (torch.randn(E, N, K, device = dev, generator = g) / K ** 0.25).to(bf16)
        dY = torch.randn(TT, N, device = dev, generator = g).to(bf16)
        keep = {"gather": gather.clone(), "m_sizes": m_sizes.clone(), "X": X.clone(), "W": W.clone(), "dY": dY.clone()}
        Xd, Wd, dYd = X.double(), W.double(), dY.double()
        ref = {"fwd": torch.empty(TT, N, dtype = torch.float64, device = dev),
               "dX": torch.zeros(TT, K, dtype = torch.float64, device = dev),
               "dW": torch.zeros(E, N, K, dtype = torch.float64, device = dev)}
        for e in range(E):
            s, t_ = starts[e], starts[e + 1]
            if t_ > s:
                ref["fwd"][s:t_] = Xd[tok[s:t_]] @ Wd[e].T
                ref["dX"][gather[s:t_].long()] = dYd[s:t_] @ Wd[e]
                ref["dW"][e] = dYd[s:t_].T @ Xd[tok[s:t_]]
        del Xd, Wd, dYd
        res["phase"] = "run"
        dump()
        for spec in args.steps.split(";"):
            parts = spec.split(":")
            kind, tile, reps = parts[0], [int(v) for v in parts[1].split(",")], int(parts[2])
            bench = len(parts) > 3 and parts[3] == "bench"
            M_, N_, K_, st, w = tile
            kw = dict(BLOCK_SIZE_M = M_, BLOCK_SIZE_N = N_, BLOCK_SIZE_K = K_, num_warps = w, num_stages = st)

            def call():
                if kind == "fwd":
                    return gi._grouped_gemm_forward_impl(X, W, topk, m_sizes, gather, permute_x = True, **kw)
                if kind == "dX":
                    return gi._grouped_gemm_dX_impl(dY, W, gather, m_sizes, topk, permute_x = True, **kw)
                return gi._grouped_gemm_dW_impl(X, dY, m_sizes, gather, topk, permute_x = True, **kw)

            rec = {"spec": spec, "rel_l2": [], "bad": None}
            res["steps"].append(rec)
            try:
                if bench:
                    rec["bench_ms"] = float(triton.testing.do_bench(call, warmup = 25, rep = 200,
                                                                    return_mode = "median"))
                    torch.cuda.synchronize()
                for i in range(reps):
                    out = call()
                    torch.cuda.synchronize()
                    a = out.double()
                    if kind == "dX" and a.numel() == TT * K:
                        a = a.view(TT, K)
                    r = float(((a - ref[kind]).norm() / ref[kind].norm()).item())
                    rec["rel_l2"].append(r)
                    if (r != r or r > 1e-2) and rec["bad"] is None:
                        rec["bad"] = i
                rec["inputs_intact"] = {k: bool(torch.equal(v, {"gather": gather, "m_sizes": m_sizes, "X": X, "W": W,
                                                                "dY": dY}[k])) for k, v in keep.items()}
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"{type(e).__name__}: {e}"[:400]
                dump()
                break
            rec["max_rel_l2"] = max(rec["rel_l2"]) if rec["rel_l2"] else None
            rec["rel_l2"] = rec["rel_l2"][:5]
            dump()
        res["phase"] = "done"
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:1500]
        res["traceback"] = traceback.format_exc()[-3000:]
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
