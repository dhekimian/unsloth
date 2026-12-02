#!/usr/bin/env python3
"""G404: old-cache replay. Plant a disk autotune cache entry whose dW config is the tile an earlier tune could pick on
gfx1151 (64x128x64, 3 stages, 8 warps), then load configs the way a model load does (get_or_autotune_moe_kernels,
fresh HOME, no force) and record what comes back. The caller then runs the returned dW tile through the state's dW
launcher vs fp64. JSON to --out.
"""
import argparse
import json
import os
import sys
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--shape", default = "16,512,256,4")
    ap.add_argument("--dw", default = "64,128,64,3,8", help = "planted dW M,N,K,stages,warps")
    args = ap.parse_args()
    E, H, I, topk = (int(v) for v in args.shape.split(","))
    res = {"shape": args.shape, "planted_dw": args.dw, "phase": "import"}

    def dump():
        with open(args.out, "w", encoding = "utf-8") as fh:
            json.dump(res, fh, indent = 2, default = str)

    dump()
    try:
        import unsloth  # noqa: F401
        import torch
        import triton
        from unsloth.kernels.moe import autotune_cache as ac
        from unsloth.kernels.moe.grouped_gemm.kernels.tuning import (
            KernelConfigBackward_dW,
            KernelConfigBackward_dX,
            KernelConfigForward,
        )

        props = torch.cuda.get_device_properties(0)
        res["env"] = {"torch": torch.__version__, "hip": torch.version.hip, "triton": triton.__version__,
                      "arch": getattr(props, "gcnArchName", None), "unsloth": unsloth.__file__,
                      "HOME": os.environ.get("HOME")}
        dtype = torch.bfloat16
        device = torch.device("cuda", torch.cuda.current_device())
        cap = torch.cuda.get_device_capability(device)
        key = ac._get_cache_key(E, H, I, topk, dtype, cap, 8192, None, device_model = ac._device_model(device))
        M_, N_, K_, st, w = (int(v) for v in args.dw.split(","))
        fwd = KernelConfigForward(BLOCK_SIZE_M = 64, BLOCK_SIZE_N = 64, BLOCK_SIZE_K = 128, num_warps = 8,
                                  num_stages = 3)
        dx = KernelConfigBackward_dX(BLOCK_SIZE_M = 64, BLOCK_SIZE_N = 64, BLOCK_SIZE_K = 128, num_warps = 8,
                                     num_stages = 3)
        dw = KernelConfigBackward_dW(BLOCK_SIZE_M = M_, BLOCK_SIZE_N = N_, BLOCK_SIZE_K = K_, num_warps = w,
                                     num_stages = st)
        ac.save_cached_config(key, fwd, dx, dw, {"num_experts": E, "hidden_dim": H, "intermediate_dim": I})
        res["cache_file"] = ac._get_cache_file_path(key)
        res["cache_file_exists"] = os.path.exists(res["cache_file"])
        ac.clear_cache()
        os.environ.pop("UNSLOTH_MOE_DISABLE_AUTOTUNE", None)
        cfgs = ac.get_or_autotune_moe_kernels(num_experts = E, hidden_dim = H, intermediate_dim = I, top_k = topk,
                                              dtype = dtype)
        res["picked"] = {k: dict(c.__dict__) for k, c in zip(("fwd", "dX", "dW"), cfgs)}
        res["tuned"] = bool(ac._autotune_completed)  # True would mean the cache was not used
        res["phase"] = "done"
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:1500]
        res["traceback"] = traceback.format_exc()[-3000:]
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
