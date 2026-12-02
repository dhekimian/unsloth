#!/usr/bin/env python3
"""G412 (from G377): MoE grouped GEMM fallback / UNSLOTH_MOE_DISABLE_AUTOTUNE configs on gfx1151. Observes only; JSON to --out.

--configs disable: get_or_autotune_moe_kernels with UNSLOTH_MOE_DISABLE_AUTOTUNE=1 (the heuristic configs)
          default: autotune_cache._get_default_configs (what a failed auto-tune falls back to)
          tuned:   autotune_cache._run_moe_autotuning (fresh HOME, no cache)
Then the picked configs run through the plain launchers at the gate_up (N 2I, K H) and down (N H, K I) GEMMs on
random top-k routing, each vs an fp64 reference; every compiled kernel's metadata.shared is recorded next to the
LDS limit. --time adds a triton.testing.do_bench median per kernel.
"""
import argparse
import json
import os
import sys
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--shape", default = "16,512,256,4", help = "E,H,I,topk")
    ap.add_argument("--configs", required = True, choices = ["disable", "default", "tuned"])
    ap.add_argument("--tokens", type = int, default = 4096)
    ap.add_argument("--time", action = "store_true")
    args = ap.parse_args()
    E, H, I, topk = (int(v) for v in args.shape.split(","))
    res = {"shape": {"E": E, "H": H, "I": I, "topk": topk}, "configs_mode": args.configs, "phase": "import"}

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
                      "unsloth": unsloth.__file__,
                      "max_shared_mem": triton.runtime.driver.active.utils.get_device_properties(0)["max_shared_mem"]}
        res["phase"] = "pick"
        dump()
        bf16 = torch.bfloat16
        try:
            if args.configs == "disable":
                os.environ["UNSLOTH_MOE_DISABLE_AUTOTUNE"] = "1"
                cfgs = ac.get_or_autotune_moe_kernels(num_experts = E, hidden_dim = H, intermediate_dim = I,
                                                      top_k = topk, dtype = bf16)
            elif args.configs == "default":
                cfgs = ac._get_default_configs(n_dim = 2 * I, k_dim = H, dtype = bf16)
            else:
                cfgs = ac._run_moe_autotuning(E, H, I, topk, bf16, 8192)
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            res["pick_error"] = f"{type(e).__name__}: {e}"[:1500]
            res["traceback"] = traceback.format_exc()[-3000:]
            res["phase"] = "pick_failed"
            dump()
            return 0
        res["picked"] = [dict(c.__dict__) for c in cfgs]
        est = getattr(ac, "_estimate_lds_rocm", None)
        if est is not None:
            res["estimate"] = [est(k, c, 2, 2) for k, c in zip(("fwd", "dX", "dW"), cfgs)]
        model = getattr(ac, "_rocm_lds_model", None)
        if model is not None:
            res["lds_model"] = list(model(None, res["env"]["max_shared_mem"]))
        dump()

        dev = "cuda"
        T = args.tokens
        TT = T * topk
        g = torch.Generator(device = dev).manual_seed(1)
        idx = torch.randint(0, E, (T, topk), device = dev, generator = g)
        flat = idx.view(-1)
        gather = torch.argsort(flat, stable = True).to(torch.int32)
        m_sizes = torch.bincount(flat, minlength = E).to(torch.int32)
        tok = gather.long() // topk
        starts = [0] + torch.cumsum(m_sizes, 0).tolist()
        fwd, dx, dw = cfgs
        res["gemms"] = {}
        for gname, (N, K) in (("gate_up", (2 * I, H)), ("down", (H, I))):
            res["phase"] = f"run_{gname}"
            dump()
            # Fitted to each GEMM's dims, as the zoo caller does per projection.
            fitted = ac._fit_configs_to_dims(tuple(type(c)(**c.__dict__) for c in cfgs), N, K)
            fwd, dx, dw = fitted
            X = (torch.randn(T, K, device = dev, generator = g) / K ** 0.25).to(bf16)
            W = (torch.randn(E, N, K, device = dev, generator = g) / K ** 0.25).to(bf16)
            dY = torch.randn(TT, N, device = dev, generator = g).to(bf16)
            calls = {
                "fwd": lambda: gi._grouped_gemm_forward_impl(
                    X, W, topk, m_sizes, gather, permute_x = True, BLOCK_SIZE_M = fwd.BLOCK_SIZE_M,
                    BLOCK_SIZE_N = fwd.BLOCK_SIZE_N, BLOCK_SIZE_K = fwd.BLOCK_SIZE_K, num_warps = fwd.num_warps,
                    num_stages = fwd.num_stages),
                "dX": lambda: gi._grouped_gemm_dX_impl(
                    dY, W, gather, m_sizes, topk, permute_x = True, BLOCK_SIZE_M = dx.BLOCK_SIZE_M,
                    BLOCK_SIZE_N = dx.BLOCK_SIZE_N, BLOCK_SIZE_K = dx.BLOCK_SIZE_K, num_warps = dx.num_warps,
                    num_stages = dx.num_stages),
                "dW": lambda: gi._grouped_gemm_dW_impl(
                    X, dY, m_sizes, gather, topk, permute_x = True, BLOCK_SIZE_M = dw.BLOCK_SIZE_M,
                    BLOCK_SIZE_N = dw.BLOCK_SIZE_N, BLOCK_SIZE_K = dw.BLOCK_SIZE_K, num_warps = dw.num_warps,
                    num_stages = dw.num_stages),
            }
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
            rec = {"N": N, "K": K, "tiles": [dict(c.__dict__) for c in fitted]}
            for kind, fn in calls.items():
                r = {}
                try:
                    out = fn()
                    torch.cuda.synchronize()
                    a = out.double()
                    if kind == "dX":
                        a = a.view(TT, K) if a.numel() == TT * K else a
                    r["rel_l2"] = float(((a - ref[kind]).norm() / ref[kind].norm()).item())
                    r["finite"] = bool(torch.isfinite(a).all())
                    if args.time:
                        r["ms"] = [float(triton.testing.do_bench(fn, warmup = 25, rep = 200, return_mode = "median"))
                                   for _ in range(3)]
                        r["median_ms"] = sorted(r["ms"])[1]
                except Exception as e:  # noqa: BLE001
                    r["error"] = f"{type(e).__name__}: {e}"[:600]
                rec[kind] = r
                res["gemms"][gname] = rec
                dump()
        # Compiled LDS per kernel the launchers built in this process (Triton's own metadata.shared).
        shared = {}
        for name, fn in (("fwd", kf._grouped_gemm_forward_kernel), ("dX", kb._grouped_gemm_dX_kernel),
                         ("dW", getattr(kb, "_grouped_gemm_dW_per_expert_kernel", None)),
                         ("dW_legacy", kb._grouped_gemm_dW_kernel)):
            vals = []
            try:
                for entry in getattr(fn, "device_caches", {}).values():
                    cache = entry[0] if isinstance(entry, tuple) else entry
                    for k in cache.values():
                        md = k.metadata
                        vals.append({"shared": int(md.shared), "num_stages": getattr(md, "num_stages", None),
                                     "num_warps": getattr(md, "num_warps", None)})
            except Exception as e:  # noqa: BLE001
                vals.append({"error": repr(e)[:200]})
            shared[name] = vals
        res["compiled_shared"] = shared
        res["ok"] = all(
            "error" not in rec[k] and rec[k].get("finite") and rec[k].get("rel_l2", 1) < 1e-2
            for rec in res["gemms"].values() for k in ("fwd", "dX", "dW")
        )
        res["phase"] = "done"
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:1500]
        res["traceback"] = traceback.format_exc()[-4000:]
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
