#!/usr/bin/env python3
"""G356 minimal repro: unsloth's MoE kernel auto-tuning (autotune_cache._run_moe_autotuning, the call
get_or_autotune_moe_kernels makes on a cache miss) at one MoE shape, in a fresh process. Observes only; JSON to --out.

Records: the phase reached (fwd / dX / dW), the exception if any, every config each Triton autotuner benchmarked
(configs_timings), the configs picked, and then (no exception only) the picked configs run through the non-autotune
launchers on the tuning inputs vs an fp64 reference (fwd, dX, dW).
"""
import argparse
import json
import logging
import os
import sys
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--shape", default = "16,512,256,4", help = "E,H,I,topk")
    ap.add_argument("--configs", default = "tuned", choices = ["tuned", "default", "heuristic"])
    args = ap.parse_args()
    E, H, I, topk = (int(v) for v in args.shape.split(","))
    res = {"shape": {"E": E, "H": H, "I": I, "topk": topk}, "phase": "import"}

    def dump():
        with open(args.out, "w", encoding = "utf-8") as fh:
            json.dump(res, fh, indent = 2, default = str)

    dump()
    try:
        import unsloth  # noqa: F401
        import torch
        import triton
        from unsloth.kernels.moe import autotune_cache as ac
        from unsloth.kernels.moe.grouped_gemm import interface as gi
        from unsloth.kernels.moe.grouped_gemm.kernels import backward as kb, forward as kf

        props = torch.cuda.get_device_properties(0)
        res["env"] = {"torch": torch.__version__, "hip": torch.version.hip, "triton": triton.__version__,
                      "device": torch.cuda.get_device_name(0), "arch": getattr(props, "gcnArchName", None),
                      "unsloth": unsloth.__file__, "sms": props.multi_processor_count}

        class Phase(logging.Handler):
            def emit(self, record):
                msg = record.getMessage()
                for key, ph in (("forward kernel", "fwd"), ("dX kernel", "dX"), ("dW kernel", "dW")):
                    if key in msg:
                        res["phase"] = ph
                        dump()

        lg = logging.getLogger("unsloth.kernels.moe.autotune_cache")
        lg.setLevel(logging.INFO)
        lg.addHandler(Phase())

        def timings(kernel):
            t = getattr(kernel, "configs_timings", None) or {}
            out = []
            for c, v in t.items():
                d = {k: x for k, x in c.kwargs.items() if k.startswith("BLOCK")}
                d.update(num_warps = c.num_warps, num_stages = c.num_stages,
                         ms = (v[0] if isinstance(v, (list, tuple)) else v))
                out.append(d)
            return out

        res["phase"] = "tune"
        res["configs_mode"] = args.configs
        dump()
        if args.configs != "tuned":
            fn = ac._get_default_configs if args.configs == "default" else ac._get_heuristic_configs
            cfgs = fn(n_dim = 2 * I, k_dim = H, dtype = torch.bfloat16)
            res["tune_ok"] = None
        try:
            if args.configs != "tuned":
                raise StopIteration
            cfgs = ac._run_moe_autotuning(E, H, I, topk, torch.bfloat16, 8192)
            torch.cuda.synchronize()
            res["tune_ok"] = True
        except StopIteration:
            pass
        except Exception as e:  # noqa: BLE001
            res["tune_ok"] = False
            res["error"] = f"{type(e).__name__}: {e}"[:1500]
            res["traceback"] = traceback.format_exc()[-4000:]
            cfgs = None
        res["benchmarked"] = {"fwd": timings(kf._autotuned_grouped_gemm_forward_kernel),
                              "dX": timings(kb._autotuned_grouped_gemm_dX_kernel),
                              "dW": timings(kb._autotuned_grouped_gemm_dW_per_expert_kernel),
                              "dWlegacy": timings(kb._autotuned_grouped_gemm_dW_kernel)}
        dump()
        if cfgs is None:
            return 0
        res["picked"] = [c.__dict__ for c in cfgs]
        res["phase"] = "check"
        dump()
        # Picked configs through the plain launchers vs fp64, on inputs like the tuning ones.
        dev = "cuda"
        T, TT, N, K = 4096, 4096 * topk, 2 * I, H
        g = torch.Generator(device = dev).manual_seed(1)
        X = torch.randn(T, K, device = dev, generator = g).bfloat16()
        W = torch.randn(E, N, K, device = dev, generator = g).bfloat16()
        dY = torch.randn(TT, N, device = dev, generator = g).bfloat16()
        idx = torch.randint(0, E, (T, topk), device = dev, generator = g)
        flat = idx.view(-1)
        gather = torch.argsort(flat, stable = True).to(torch.int32)
        m_sizes = torch.bincount(flat, minlength = E).to(torch.int32)
        fwd, dx, dw = cfgs
        y = gi._grouped_gemm_forward_impl(X, W, topk, m_sizes, gather, permute_x = True,
                                          BLOCK_SIZE_M = fwd.BLOCK_SIZE_M, BLOCK_SIZE_N = fwd.BLOCK_SIZE_N,
                                          BLOCK_SIZE_K = fwd.BLOCK_SIZE_K, num_warps = fwd.num_warps,
                                          num_stages = fwd.num_stages)
        dX = gi._grouped_gemm_dX_impl(dY, W, gather, m_sizes, topk, permute_x = True,
                                      BLOCK_SIZE_M = dx.BLOCK_SIZE_M, BLOCK_SIZE_N = dx.BLOCK_SIZE_N,
                                      BLOCK_SIZE_K = dx.BLOCK_SIZE_K, num_warps = dx.num_warps,
                                      num_stages = dx.num_stages)
        dW = gi._grouped_gemm_dW_impl(X, dY, m_sizes, gather, topk, permute_x = True,
                                      BLOCK_SIZE_M = dw.BLOCK_SIZE_M, BLOCK_SIZE_N = dw.BLOCK_SIZE_N,
                                      BLOCK_SIZE_K = dw.BLOCK_SIZE_K, num_warps = dw.num_warps,
                                      num_stages = dw.num_stages)
        torch.cuda.synchronize()
        Xd, Wd, dYd = X.double(), W.double(), dY.double()
        tok = gather.long() // topk
        starts = [0] + torch.cumsum(m_sizes, 0).tolist()
        yr = torch.empty(TT, N, dtype = torch.float64, device = dev)
        dxr = torch.zeros(TT, K, dtype = torch.float64, device = dev)
        dwr = torch.zeros(E, N, K, dtype = torch.float64, device = dev)
        for e in range(E):
            s, t_ = starts[e], starts[e + 1]
            if t_ > s:
                yr[s:t_] = Xd[tok[s:t_]] @ Wd[e].T
                dxr[gather[s:t_].long()] = dYd[s:t_] @ Wd[e]
                dwr[e] = dYd[s:t_].T @ Xd[tok[s:t_]]
        res["check"] = {}
        for name, a, r in (("fwd", y, yr), ("dX", dX, dxr), ("dW", dW, dwr)):
            a = a.double()
            res["check"][name] = {"rel_l2": float(((a - r).norm() / r.norm()).item()),
                                  "finite": bool(torch.isfinite(a).all())}
        res["check_ok"] = all(v["finite"] and v["rel_l2"] < 1e-2 for v in res["check"].values())
        res["phase"] = "done"
    except Exception as e:  # noqa: BLE001
        res["error"] = res.get("error") or f"{type(e).__name__}: {e}"[:1500]
        res["traceback"] = traceback.format_exc()[-4000:]
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
