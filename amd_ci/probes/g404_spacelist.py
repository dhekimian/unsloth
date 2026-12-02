#!/usr/bin/env python3
"""G404: the MoE grouped GEMM autotune space this checkout's Triton autotuners would benchmark. JSON to --out.

For each problem (shape, gemm, dtype) the state's own early_config_prune runs on the state's own config list with the
kwargs the launcher passes, so the result is exactly the list of configs the autotuner times (before Triton drops the
ones that raise OutOfResources). Also records the full unpruned list.
"""
import argparse
import json
import sys
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--problems", required = True, help = "JSON list of [shape, gemm, dtype, tokens]")
    args = ap.parse_args()
    res = {"phase": "import", "spaces": {}}
    try:
        import unsloth  # noqa: F401
        import torch
        import triton
        from unsloth.kernels.moe.grouped_gemm.kernels import autotuning as at
        from unsloth.kernels.moe.grouped_gemm.kernels import backward as kb

        res["env"] = {"torch": torch.__version__, "hip": torch.version.hip, "triton": triton.__version__,
                      "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None),
                      "unsloth": unsloth.__file__}

        def tiles(cs):
            return [[c.kwargs["BLOCK_SIZE_M"], c.kwargs["BLOCK_SIZE_N"], c.kwargs["BLOCK_SIZE_K"], c.num_stages,
                     c.num_warps] for c in cs]

        for shape, gemm, dtype, tokens in json.loads(args.problems):
            E, H, I, topk = (int(v) for v in shape.split(","))
            dt = torch.bfloat16 if dtype == "bf16" else torch.float32
            x = torch.empty(1, 1, device = "cuda", dtype = dt)
            kw = dict(x_ptr = x, w_ptr = x, NUM_TOKENS = tokens, NUM_EXPERTS = E, PERMUTE_X = gemm == "gate_up",
                      PERMUTE_Y = gemm == "down")
            key = f"{shape}|{gemm}|{dtype}|{tokens}"
            res["spaces"][key] = {
                "dW_full": tiles(at.get_dW_kernel_configs()),
                "dW_pe": tiles(kb._prune_dW_per_expert_configs(at.get_dW_kernel_configs(), None, **kw)),
                "dW_legacy": tiles(at.prune_kernel_configs_backward_dW(at.get_dW_kernel_configs(), None, **kw)),
                "fwd": tiles(at.prune_kernel_configs_fwd(at.get_forward_configs(), None, **kw)),
                "dX": tiles(at.prune_dX_configs(at.get_dX_kernel_configs(), None, **kw)),
            }
        res["phase"] = "done"
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:1500]
        res["traceback"] = traceback.format_exc()[-3000:]
    with open(args.out, "w", encoding = "utf-8") as fh:
        json.dump(res, fh, indent = 2, default = str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
