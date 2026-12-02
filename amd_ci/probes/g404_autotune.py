#!/usr/bin/env python3
"""G404: what the state's MoE autotuner picks on this GPU. Fresh HOME (no disk cache), one process per call.

get_or_autotune_moe_kernels(E, H, I, topk, bf16) as a model load would call it; records whether tuning completed (or
fell back / died), the three picked configs, and the dW autotuner's per-config timings (Triton's configs_timings,
which lists every config it benchmarked). JSON to --out, rewritten as phases complete.
"""
import argparse
import json
import os
import sys
import time
import traceback


def cfg_str(c):
    kw = c.kwargs
    return f"{kw.get('BLOCK_SIZE_M')}x{kw.get('BLOCK_SIZE_N')}x{kw.get('BLOCK_SIZE_K')} s{c.num_stages} w{c.num_warps}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--shape", required = True, help = "E,H,I,topk")
    args = ap.parse_args()
    E, H, I, topk = (int(v) for v in args.shape.split(","))
    res = {"shape": args.shape, "phase": "import", "pid": os.getpid()}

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
        from unsloth.kernels.moe.grouped_gemm.kernels import backward as kb

        props = torch.cuda.get_device_properties(0)
        res["env"] = {"torch": torch.__version__, "hip": torch.version.hip, "triton": triton.__version__,
                      "arch": getattr(props, "gcnArchName", None), "unsloth": unsloth.__file__,
                      "HOME": os.environ.get("HOME")}
        import logging

        msgs = []

        class _Grab(logging.Handler):
            def emit(self, record):
                if record.levelno >= logging.WARNING:
                    msgs.append(record.getMessage()[:600])

        logging.getLogger(ac.__name__).addHandler(_Grab())
        res["log_warnings"] = msgs
        res["phase"] = "autotune"
        dump()
        t0 = time.time()
        try:
            cfgs = ac.get_or_autotune_moe_kernels(num_experts = E, hidden_dim = H, intermediate_dim = I, top_k = topk,
                                                  dtype = torch.bfloat16)
            res["picked"] = {k: dict(c.__dict__) for k, c in zip(("fwd", "dX", "dW"), cfgs)}
        except Exception as e:  # noqa: BLE001
            res["autotune_error"] = f"{type(e).__name__}: {e}"[:800]
        res["autotune_s"] = round(time.time() - t0, 1)
        res["completed"] = bool(ac._autotune_completed)
        per_expert = gi._use_per_expert_dW_kernel()
        tuner = gi._autotuner_for(kb._autotuned_grouped_gemm_dW_per_expert_kernel if per_expert
                                  else kb._autotuned_grouped_gemm_dW_kernel, torch.device("cuda", 0))
        timings = getattr(tuner, "configs_timings", None) or {}
        res["dW_timings"] = sorted(([cfg_str(c), (t[0] if isinstance(t, (list, tuple)) else t)]
                                    for c, t in timings.items()), key = lambda x: (x[1] != x[1], x[1]))
        best = getattr(tuner, "best_config", None)
        res["dW_best"] = cfg_str(best) if best is not None else None
        res["dW_n_benchmarked"] = len(timings)
        try:
            torch.ones(4, device = "cuda").sum().item()
            torch.cuda.synchronize()
            res["context_alive"] = True
        except Exception as e:  # noqa: BLE001
            res["context_alive"] = False
            res["context_error"] = f"{type(e).__name__}: {e}"[:400]
        res["phase"] = "done"
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:1500]
        res["traceback"] = traceback.format_exc()[-3000:]
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
