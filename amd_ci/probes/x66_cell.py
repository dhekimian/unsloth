#!/usr/bin/env python3
"""X66 cell: how much of a Qwen3-VL-30B-A3B MoE block's training step on gfx1151 is the input-major expert weight
copy (transpose(-2, -1).contiguous()) the unsloth_triton backend does on every forward. Observes only: JSON to --out.

Real layer dims (hidden 2048, moe_intermediate 768, 128 experts, top-8), random bf16 weights, frozen experts (LoRA
training), X requires grad. Times: (1) the two weight copies alone, (2) the sparse MoE block fwd+bwd, (3) the block
fwd alone (a gradient-checkpointing replay repeats it), plus a profiled fwd+bwd with the copy kernels' device time.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import traceback


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--tokens", default = "4096,8192")
    ap.add_argument("--iters", type = int, default = 10)
    ap.add_argument("--rounds", type = int, default = 5)
    args = ap.parse_args()
    res: dict = {"stage": "start", "runs": {}}

    def dump():
        with open(args.out, "w", encoding = "utf-8") as fh:
            json.dump(res, fh, indent = 2, default = str)

    dump()
    try:
        import unsloth  # noqa: F401  (applies unsloth_zoo's temporary patches)
        import torch
        from unsloth.models._utils import TEMPORARY_PATCHES  # noqa: F401
        from transformers.models.qwen3_vl_moe import modeling_qwen3_vl_moe as m
        try:
            from unsloth_zoo.temporary_patches.moe_utils import select_moe_backend
            res["moe_backend"] = str(select_moe_backend())
        except Exception as e:  # noqa: BLE001
            res["moe_backend"] = repr(e)
        res["env"] = {"torch": torch.__version__, "hip": torch.version.hip, "device": torch.cuda.get_device_name(0),
                      "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None),
                      "unsloth_file": unsloth.__file__,
                      "UNSLOTH_MOE_BACKEND": os.environ.get("UNSLOTH_MOE_BACKEND")}
        try:
            from unsloth_zoo.temporary_patches.qwen3_vl_moe import patch_qwen3_vl_moe
            patch_qwen3_vl_moe()
        except Exception as e:  # noqa: BLE001
            res["patch_error"] = repr(e)
        cfg = m.Qwen3VLMoeTextConfig(hidden_size = 2048, moe_intermediate_size = 768, num_experts = 128,
                                     num_experts_per_tok = 8, intermediate_size = 6144, num_hidden_layers = 1,
                                     num_attention_heads = 32, num_key_value_heads = 4, head_dim = 128,
                                     vocab_size = 1024)
        torch.manual_seed(0)
        blk = m.Qwen3VLMoeTextSparseMoeBlock(cfg).to("cuda", torch.bfloat16)
        for n, p in blk.named_parameters():
            with torch.no_grad():
                p.normal_(0, 0.02)
            p.requires_grad_(False)
        ex = blk.experts
        res["experts"] = {"class": type(ex).__name__, "forward": getattr(type(ex).forward, "__qualname__", None),
                          "forward_module": getattr(type(ex).forward, "__module__", None),
                          "gate_up_proj": list(ex.gate_up_proj.shape), "down_proj": list(ex.down_proj.shape)}
        res["stage"] = "built"
        dump()

        ev = lambda: torch.cuda.Event(enable_timing = True)  # noqa: E731

        def timed(fn, iters):
            fn()
            torch.cuda.synchronize()
            s, e = ev(), ev()
            s.record()
            for _ in range(iters):
                fn()
            e.record()
            torch.cuda.synchronize()
            return s.elapsed_time(e) / iters

        def copies():
            a = ex.gate_up_proj.transpose(-2, -1).contiguous()
            b = ex.down_proj.transpose(-2, -1).contiguous()
            return a, b

        for T in [int(t) for t in args.tokens.split(",")]:
            x = torch.randn(1, T, 2048, device = "cuda", dtype = torch.bfloat16) * 0.5
            gy = torch.randn(1, T, 2048, device = "cuda", dtype = torch.bfloat16)

            def fwd():
                with torch.no_grad():
                    blk(x)

            def fwdbwd():
                xi = x.detach().requires_grad_(True)
                out = blk(xi)
                out = out[0] if isinstance(out, tuple) else out
                out.backward(gy)

            for f in (fwd, fwdbwd, copies):
                for _ in range(3):
                    f()
            samples = {"copies": [], "fwd": [], "fwdbwd": []}
            for r in range(args.rounds):
                for name, f in (("copies", copies), ("fwd", fwd), ("fwdbwd", fwdbwd)):
                    samples[name].append(timed(f, args.iters))
            rec = res["runs"][str(T)] = {k: {"median_ms": statistics.median(v), "min_ms": min(v), "max_ms": max(v)}
                                          for k, v in samples.items()}
            dump()
            from torch.profiler import ProfilerActivity, profile
            with profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                fwdbwd()
                torch.cuda.synchronize()
            rows = []
            for e in prof.key_averages():
                dt = getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0) or 0
                if dt > 0:
                    rows.append([e.key[:140], e.count, round(dt / 1000.0, 3)])
            rows.sort(key = lambda r: -r[2])
            rec["profile_fwdbwd_top"] = rows[:25]
            kern = [r for r in rows if not r[0].startswith(("aten::", "GroupedGemm", "autograd::", "Optimizer"))]
            rec["profile_copy_like_ms"] = round(sum(r[2] for r in kern if "copy" in r[0].lower()), 3)
            rec["profile_total_ms"] = round(sum(r[2] for r in kern), 3)
            dump()
        res["stage"] = "done"
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:3000]
        res["traceback"] = traceback.format_exc()[-5000:]
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
