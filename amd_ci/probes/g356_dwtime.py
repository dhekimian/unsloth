#!/usr/bin/env python3
"""G356: per-expert vs legacy MoE dW kernel time on this GPU, each at its own autotuned config, through the unsloth
launcher (the checkout on PYTHONPATH). Shapes: the real Qwen3-VL-30B-A3B gate_up (permute_x) and down (permute_y) dW.
Rounds interleave the two kernels; each round is a triton do_bench median. Outputs also go against fp32 references.
JSON to --out."""
import argparse
import json
import os
import statistics
import sys
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--shape", default = "128,2048,768,8")
    ap.add_argument("--tokens", type = int, default = 4096)
    ap.add_argument("--rounds", type = int, default = 5)
    ap.add_argument("--kernels", default = "per_expert,legacy")
    ap.add_argument("--variant", default = "", help = "scalar_mstart: the per-expert dW kernel variant (g356_dwstress)")
    ap.add_argument("--repo", default = "")
    args = ap.parse_args()
    E, H, I, topk = (int(v) for v in args.shape.split(","))
    res = {"shape": [E, H, I, topk], "tokens": args.tokens}

    def dump():
        with open(args.out, "w", encoding = "utf-8") as fh:
            json.dump(res, fh, indent = 2, default = str)

    try:
        import unsloth  # noqa: F401
        import torch
        import triton
        from unsloth.kernels.moe.grouped_gemm import interface as gi
        torch.backends.cuda.matmul.allow_tf32 = False
        if args.variant:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import g356_dwstress
            from unsloth.kernels.moe.grouped_gemm.kernels import autotuning as UA, backward as UB
            _, VB = g356_dwstress.load_kernels(args.repo, args.variant, os.path.dirname(os.path.abspath(args.out)))
            jit = VB._grouped_gemm_dW_per_expert_kernel
            gi._grouped_gemm_dW_per_expert_kernel = jit
            gi._autotuned_grouped_gemm_dW_per_expert_kernel = triton.autotune(
                configs = UA.get_dW_kernel_configs(),
                prune_configs_by = {"early_config_prune": UB._prune_dW_per_expert_configs},
                key = ["NUM_EXPERTS", "N", "K", "PERMUTE_X", "PERMUTE_Y"],
            )(jit)
        res["variant"] = args.variant
        res["buffer_ops_env"] = os.environ.get("AMDGCN_USE_BUFFER_OPS")
        res["env"] = {"torch": torch.__version__, "triton": triton.__version__, "unsloth": unsloth.__file__,
                      "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)}
        T = args.tokens
        TT = T * topk
        g = torch.Generator(device = "cuda").manual_seed(0)
        flat = torch.topk(torch.rand(T, E, device = "cuda", generator = g), topk, dim = -1).indices.reshape(-1)
        gather = torch.argsort(flat, stable = True).to(torch.int32)
        m_sizes = torch.bincount(flat, minlength = E).to(torch.int32)
        cases = {
            # gate_up dW: X [T, H] gathered, dY [TT, 2I]
            "gate_up": (torch.randn(T, H, device = "cuda", generator = g).bfloat16(),
                        torch.randn(TT, 2 * I, device = "cuda", generator = g).bfloat16(), True, False),
            # down dW: X [TT, I] in expert order, dY [TT, H] gathered
            "down": (torch.randn(TT, I, device = "cuda", generator = g).bfloat16(),
                     torch.randn(TT, H, device = "cuda", generator = g).bfloat16(), False, True),
        }
        starts = [0] + torch.cumsum(m_sizes, 0).tolist()
        res["cases"] = {}
        for name, (X, dY, px, py) in cases.items():
            rec = res["cases"][name] = {}
            ref = None
            fns = {}
            for kern in args.kernels.split(","):
                os.environ["UNSLOTH_MOE_DW_KERNEL"] = kern

                def run(X = X, dY = dY, px = px, py = py):
                    return gi._grouped_gemm_dW_impl(X, dY, m_sizes, gather, topk, permute_x = px, permute_y = py,
                                                    autotune = True)
                try:
                    out = run()
                    torch.cuda.synchronize()
                    if ref is None:
                        N, K = dY.shape[1], X.shape[1]
                        ref = torch.zeros(E, N, K, device = "cuda")
                        for e in range(E):
                            s, t_ = starts[e], starts[e + 1]
                            if t_ > s:
                                rows = torch.arange(s, t_, device = "cuda")
                                xr = gather[rows].long() // topk if px else rows
                                dr = gather[rows].long() if py else rows
                                ref[e] = dY[dr].float().T @ X[xr].float()
                    rec[kern] = {"rel_l2": float((out.float() - ref).norm() / ref.norm()),
                                 "finite": bool(torch.isfinite(out).all())}
                    fns[kern] = run
                except Exception as e:  # noqa: BLE001
                    rec[kern] = {"error": f"{type(e).__name__}: {e}"[:400]}
                    if "illegal" in str(e).lower():
                        raise
                dump()
            times = {k: [] for k in fns}
            for _ in range(args.rounds):
                for kern, fn in fns.items():
                    os.environ["UNSLOTH_MOE_DW_KERNEL"] = kern
                    times[kern].append(triton.testing.do_bench(fn, warmup = 25, rep = 200))
            for kern, v in times.items():
                rec[kern].update(ms = v, median_ms = statistics.median(v))
            dump()
        res["done"] = True
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:1500]
        res["traceback"] = traceback.format_exc()[-3000:]
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
