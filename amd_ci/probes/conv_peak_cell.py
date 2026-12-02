#!/usr/bin/env python3
"""zoo #3150 follow-up cell: vendored fla causal conv1d backward peak memory, trainable vs frozen filter, on the
state's checkout. The body of tests/test_vendor_fla_conv_frozen_filter.py's subprocess with the `p0 < p1`
assertion replaced by recording. Per case (act x bias x mode, 12): 1 warm-up each variant, then REPEATS repeats
each of trainable / frozen, recording peak, memory_allocated before / after and the bwd autotuner's best_config.
--force-config BD:num_warps pins the bwd kernel's autotuner to one config (both variants). Then the kill switch.
Observes only; JSON via --out."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

os.environ["UNSLOTH_IS_PRESENT"] = "1"
os.environ["UNSLOTH_VENDORED_FLA_NO_AUTORUN"] = "1"


def _cfg(c):
    if c is None:
        return None
    try:
        return {"kwargs": dict(c.kwargs), "num_warps": c.num_warps, "num_stages": c.num_stages}
    except Exception:  # noqa: BLE001
        return str(c)


def _autotuner(k):
    obj, seen = k, 0
    while obj is not None and not hasattr(obj, "configs") and seen < 6:
        obj, seen = getattr(obj, "fn", None), seen + 1
    return obj if obj is not None and hasattr(obj, "configs") else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--repeats", type = int, default = 3)
    ap.add_argument("--force-config", default = "")
    a = ap.parse_args()
    res: dict = {"stage": "start", "cases": [], "force_config": a.force_config}

    def dump():
        a.out.write_text(json.dumps(res, indent = 2, default = str), encoding = "utf-8")

    try:
        import torch
        import triton
        from unsloth_zoo.temporary_patches.fla_vendor import patch_vendor_fla
        patch_vendor_fla()
        import fla.modules.conv.triton.ops as ops
        import fla.modules.conv.triton.kernels as kernels
        from fla.modules.conv.triton import CausalConv1dFunction
        res.update(torch = torch.__version__, hip = torch.version.hip, triton = triton.__version__,
                   arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None),
                   ops_file = ops.__file__, has_frozen_counter = hasattr(ops, "FROZEN_FILTER_BWD_CALLS"))
        at = _autotuner(kernels.causal_conv1d_bwd_kernel)
        res["autotuner_type"] = type(at).__name__ if at is not None else None
        res["n_configs"] = len(at.configs) if at is not None else None
        if a.force_config:
            bd, nw = (int(v) for v in a.force_config.split(":"))
            at.configs = [triton.Config({"BD": bd}, num_warps = nw)]
            if isinstance(getattr(at, "cache", None), dict):
                at.cache.clear()
            res["forced"] = _cfg(at.configs[0])
        dump()

        dev, dtype = "cuda", torch.bfloat16
        D, W = 1024, 4

        def run(x, w, b, h0, act, cu, frozen):
            x = x.detach().clone().requires_grad_(True)
            w = w.detach().clone().requires_grad_(not frozen)
            b = None if b is None else b.detach().clone().requires_grad_(True)
            h0 = None if h0 is None else h0.detach().clone().requires_grad_(True)
            y, _ = CausalConv1dFunction.apply(x, w, b, None, h0, False, act, cu, None, None, 64)
            torch.manual_seed(1)
            dy = torch.randn_like(y)
            before = getattr(ops, "FROZEN_FILTER_BWD_CALLS", 0)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            y.backward(dy)
            torch.cuda.synchronize()
            after = torch.cuda.memory_allocated()
            peak = torch.cuda.max_memory_allocated() - base
            rec = {"peak": int(peak), "alloc_before": int(base), "alloc_after": int(after),
                   "engaged": getattr(ops, "FROZEN_FILTER_BWD_CALLS", 0) - before,
                   "dw_none": w.grad is None, "best_config": _cfg(getattr(at, "best_config", None))}
            grads = [x.grad, None if b is None else b.grad, None if h0 is None else h0.grad]
            return y.detach(), grads, rec

        torch.manual_seed(0)
        for act in ("silu", None):
            for has_bias in (True, False):
                for mode in ("dense", "varlen", "h0"):
                    case = {"act": act, "bias": has_bias, "mode": mode, "trainable": [], "frozen": []}
                    res["cases"].append(case)
                    try:
                        B, T = (2, 700) if mode != "varlen" else (1, 900)
                        x = torch.randn(B, T, D, device = dev, dtype = dtype)
                        w = torch.randn(D, W, device = dev, dtype = dtype) * 0.3
                        b = torch.randn(D, device = dev, dtype = dtype) if has_bias else None
                        cu = torch.tensor([0, 5, 300, 301, 900], device = dev, dtype = torch.long) if mode == "varlen" else None
                        h0 = torch.randn(B, D, W, device = dev, dtype = dtype) if mode == "h0" else None
                        _, _, wt = run(x, w, b, h0, act, cu, frozen = False)
                        _, _, wf = run(x, w, b, h0, act, cu, frozen = True)
                        case["warmup"] = {"trainable": wt, "frozen": wf}
                        bit = []
                        for _ in range(a.repeats):
                            y1, g1, r1 = run(x, w, b, h0, act, cu, frozen = False)
                            y0, g0, r0 = run(x, w, b, h0, act, cu, frozen = True)
                            case["trainable"].append(r1)
                            case["frozen"].append(r0)
                            eq = {"y": bool(torch.equal(y0, y1))}
                            for name, p, q in zip(("dx", "dbias", "dh0"), g0, g1):
                                if p is None or q is None:
                                    eq[name] = None if (p is None and q is None) else "one side None"
                                elif name == "dbias":
                                    eq[name] = float((p.float() - q.float()).abs().max())
                                else:
                                    eq[name] = bool(torch.equal(p, q))
                            bit.append(eq)
                        case["equality"] = bit
                        case["frozen_minus_trainable"] = [f["peak"] - t["peak"] for t, f in
                                                          zip(case["trainable"], case["frozen"])]
                        if isinstance(getattr(at, "cache", None), dict):
                            case["autotune_cache"] = {str(k): _cfg(v) for k, v in at.cache.items()}
                    except Exception as e:  # noqa: BLE001
                        case["error"] = repr(e)[:400]
                        case["traceback"] = traceback.format_exc()[-2000:]
                    dump()
        # Kill switch: the frozen filter computes (and discards) dw again.
        ks: dict = {}
        res["kill_switch"] = ks
        try:
            ops._FROZEN_FILTER_BWD = False
            x = torch.randn(2, 300, D, device = dev, dtype = dtype)
            w = torch.randn(D, W, device = dev, dtype = dtype)
            _, _, r = run(x, w, None, None, "silu", None, frozen = True)
            ks.update(engaged = r["engaged"], dw_none = r["dw_none"], ok = r["engaged"] == 0 and r["dw_none"])
        except Exception as e:  # noqa: BLE001
            ks["error"] = repr(e)[:400]
        res["stage"] = "done"
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)[:500]
        res["traceback"] = traceback.format_exc()[-3000:]
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
