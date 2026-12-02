#!/usr/bin/env python3
"""X46 standalone SDPA GQA contiguity benchmark (torch only, no unsloth).

Arms (bsz 1, 32 q heads / 8 kv heads, head_dim 128, bf16, causal):
  A   Q/K/V = [B,T,H,D] contiguous .transpose(1,2) views, sdpa(enable_gqa=True)
  A2  identical to A (A/A noise arm)
  B   same views, .contiguous() on each inside the timed region, enable_gqa=True
  C   expand branch: K/V expanded to 32 heads + .contiguous(), Q.contiguous(), no enable_gqa (info)
Writes JSON to --out.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback

import torch
import torch.nn.functional as F

B, HQ, HKV, D = 1, 32, 8, 128
DT = torch.bfloat16


def make(T, seed = 0):
    g = torch.Generator(device = "cuda").manual_seed(seed)
    q = torch.randn(B, T, HQ, D, device = "cuda", dtype = DT, generator = g)
    k = torch.randn(B, T, HKV, D, device = "cuda", dtype = DT, generator = g)
    v = torch.randn(B, T, HKV, D, device = "cuda", dtype = DT, generator = g)
    dout = torch.randn(B, HQ, T, D, device = "cuda", dtype = DT, generator = g)
    return q, k, v, dout


def arm_fn(name):
    def A(q0, k0, v0):
        q, k, v = q0.transpose(1, 2), k0.transpose(1, 2), v0.transpose(1, 2)
        return F.scaled_dot_product_attention(q, k, v, is_causal = True, enable_gqa = True)

    def Bc(q0, k0, v0):
        q, k, v = q0.transpose(1, 2), k0.transpose(1, 2), v0.transpose(1, 2)
        return F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous(),
                                              is_causal = True, enable_gqa = True)

    def C(q0, k0, v0):
        q, k, v = q0.transpose(1, 2), k0.transpose(1, 2), v0.transpose(1, 2)
        T = k.shape[2]
        k = k[:, :, None].expand(B, HKV, HQ // HKV, T, D).reshape(B, HQ, T, D)
        v = v[:, :, None].expand(B, HKV, HQ // HKV, T, D).reshape(B, HQ, T, D)
        return F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous(), is_causal = True)

    return {"A": A, "A2": A, "B": Bc, "C": C}[name]


def step(fn, leaves, dout, mode):
    q, k, v = leaves
    if mode == "fwd":
        with torch.no_grad():
            fn(q, k, v)
    else:
        for t in leaves:
            t.grad = None
        out = fn(q, k, v)
        out.backward(dout)


def time_arm(fn, leaves, dout, mode, iters):
    step(fn, leaves, dout, mode)  # per-round warmup
    s, e = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
    torch.cuda.synchronize()
    s.record()
    for _ in range(iters):
        step(fn, leaves, dout, mode)
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def kernels(fn, leaves, dout, mode):
    from torch.profiler import ProfilerActivity, profile
    torch.cuda.synchronize()
    with profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        step(fn, leaves, dout, mode)
        torch.cuda.synchronize()
    rows = []
    for ev in prof.key_averages():
        dt = getattr(ev, "device_time_total", None)
        if dt is None:
            dt = getattr(ev, "cuda_time_total", 0)
        if dt and dt > 0 and getattr(ev, "self_device_time_total", getattr(ev, "self_cuda_time_total", 0)) > 0:
            rows.append((ev.key, round(dt / 1000.0, 3)))
    rows.sort(key = lambda r: -r[1])
    ops = sorted({ev.key for ev in prof.key_averages() if "attention" in ev.key or "sdpa" in ev.key.lower()
                  or "flash" in ev.key.lower() or "efficient" in ev.key.lower() or ev.key.startswith("aten::_scaled")})
    return {"device_kernels_ms": rows[:12], "aten_attention_ops": ops}


def try_backends(fn, leaves, dout):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    res = {}
    for nm in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH", "CUDNN_ATTENTION"):
        be = getattr(SDPBackend, nm, None)
        if be is None:
            res[nm] = "absent"
            continue
        try:
            with sdpa_kernel([be]):
                step(fn, leaves, dout, "fwdbwd")
            torch.cuda.synchronize()
            res[nm] = "ok"
        except Exception as ex:  # noqa: BLE001
            res[nm] = f"{type(ex).__name__}: {str(ex).splitlines()[0][:200] if str(ex) else ''}"
    return res


def parity(T):
    q, k, v, dout = make(T, seed = 1)
    outs = {}
    for name in ("A", "B", "C"):
        leaves = [t.clone().requires_grad_(True) for t in (q, k, v)]
        o = arm_fn(name)(*leaves)
        o.backward(dout)
        outs[name] = [o.detach().float()] + [t.grad.float() for t in leaves]
    res = {}
    for other in ("B", "C"):
        res[f"A_vs_{other}"] = {
            nm: {"max_abs": float((x - y).abs().max()), "bit_identical": bool(torch.equal(x, y))}
            for nm, x, y in zip(("out", "dq", "dk", "dv"), outs["A"], outs[other])
        }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--seqs", default = "2048,8192")
    ap.add_argument("--rounds", type = int, default = 7)
    ap.add_argument("--iters", type = int, default = 10)
    args = ap.parse_args()
    res = {"env": {"torch": torch.__version__, "hip": torch.version.hip,
                   "device": torch.cuda.get_device_name(0),
                   "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None),
                   "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"),
                   "flash_sdp_enabled": torch.backends.cuda.flash_sdp_enabled(),
                   "mem_efficient_sdp_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
                   "math_sdp_enabled": torch.backends.cuda.math_sdp_enabled()},
           "shapes": {}}

    def dump():
        with open(args.out, "w", encoding = "utf-8") as fh:
            json.dump(res, fh, indent = 2)

    dump()
    arms = ["A", "A2", "B", "C"]
    for T in [int(x) for x in args.seqs.split(",")]:
        sh = res["shapes"][str(T)] = {}
        try:
            q, k, v, dout = make(T)
            leaves = [t.requires_grad_(True) for t in (q, k, v)]
            sh["backends_forced_A"] = try_backends(arm_fn("A"), leaves, dout)
            sh["backends_forced_B"] = try_backends(arm_fn("B"), leaves, dout)
            sh["kernels"] = {f"{a}_{m}": kernels(arm_fn(a), leaves, dout, m)
                             for a in ("A", "B", "C") for m in ("fwd", "fwdbwd")}
            sh["parity"] = parity(T)
            for mode in ("fwd", "fwdbwd"):
                for a in arms:  # global warmup
                    for _ in range(3):
                        step(arm_fn(a), leaves, dout, mode)
                samples = {a: [] for a in arms}
                for r in range(args.rounds):
                    order = arms[r % len(arms):] + arms[:r % len(arms)]
                    for a in order:
                        samples[a].append(time_arm(arm_fn(a), leaves, dout, mode, args.iters))
                sh[mode] = {a: {"median_ms": statistics.median(s), "min_ms": min(s), "max_ms": max(s),
                                "samples_ms": s} for a, s in samples.items()}
                dump()
            del q, k, v, dout, leaves
            torch.cuda.empty_cache()
        except Exception as ex:  # noqa: BLE001
            sh["error"] = f"{type(ex).__name__}: {ex}"[:2000]
            sh["traceback"] = traceback.format_exc()[-4000:]
        dump()
    res["done"] = True
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
