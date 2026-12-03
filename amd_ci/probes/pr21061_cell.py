#!/usr/bin/env python3
"""Kernel cell of the unsloth #21061 check. Observes only; JSON to --out (never stdout), rewritten after each step.

For bf16 / fp16 / fp32 and shapes (64, 4096), (7, 1000): fixed-seed random DW, e, g; calls
swiglu_DWf_DW_dfg_kernel, geglu_exact_backward_kernel, geglu_approx_backward_kernel and _DWf_DW_dfg_traced on clones;
records sha256 of the three in-place outputs (h, df, de) so base and head can be compared bitwise.
Overflow set (16, 4096), |DW|,|g| in (100, 400) random sign, e in (-13, 1), per dtype: counts non-finite de where the
fp64 reference de = DW*g*f'(e) is representable in the dtype (the defect), total non-finite de, and the number of
such cases.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True, type = Path)
a = ap.parse_args()
res: dict = {"stage": "start"}


def dump():
    a.out.write_text(json.dumps(res, indent = 1, default = str), encoding = "utf-8")


dump()
try:
    import torch
    res["torch"] = torch.__version__
    res["hip"] = getattr(torch.version, "hip", None)
    res["gpu"] = torch.cuda.is_available()
    res["device"] = torch.cuda.get_device_name() if res["gpu"] else None
    try:
        import triton
        res["triton"] = triton.__version__
    except Exception as e:  # noqa: BLE001
        res["triton"] = None
        res["triton_error"] = repr(e)[:300]
    dump()
    import unsloth
    res["unsloth_file"] = unsloth.__file__
    from unsloth.kernels.geglu import geglu_approx_backward_kernel, geglu_exact_backward_kernel
    from unsloth.kernels.swiglu import _DWf_DW_dfg_traced, swiglu_DWf_DW_dfg_kernel
    import unsloth.kernels.swiglu as sw
    res["swiglu_file"] = sw.__file__
    res["stage"] = "imported"
    dump()
except Exception as e:  # noqa: BLE001
    res["error"] = repr(e)[:800]
    res["traceback"] = traceback.format_exc()[-3000:]
    dump()
    raise SystemExit(0)

KERNELS = {"swiglu": swiglu_DWf_DW_dfg_kernel, "geglu_exact": geglu_exact_backward_kernel,
           "geglu_approx": geglu_approx_backward_kernel, "swiglu_traced": _DWf_DW_dfg_traced}
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
SHAPES = [(64, 4096), (7, 1000)]


def sha(t):
    t = t.detach().contiguous().cpu()
    return hashlib.sha256(t.view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()[:20]


def deriv64(kind, e):
    e = e.double()
    if kind.startswith("swiglu"):
        se = torch.sigmoid(e)
        return se * (1 + e * (1 - se))
    if kind == "geglu_exact":
        return 0.5 * (1 + torch.erf(e / math.sqrt(2))) + e * torch.exp(-0.5 * e * e) / math.sqrt(2 * math.pi)
    s = math.sqrt(2 / math.pi) * e
    b = s * 0.044715 * e * e
    T = 1 + torch.tanh(s + b)
    return 0.5 * T - 0.5 * T * (T - 2) * (s + 3 * b)


def call(kind, DW, e, g):
    out = KERNELS[kind](DW.clone(), e.clone(), g.clone())
    torch.cuda.synchronize()
    return out


res["random"] = {}
res["overflow"] = {}
res["kernel_calls_ok"] = 0
res["kernel_calls_failed"] = 0
for dn, dt in DTYPES.items():
    for shape in SHAPES:
        gen = torch.Generator(device = "cuda").manual_seed(1234)
        DW = torch.randn(shape, device = "cuda", generator = gen).to(dt)
        e = (torch.randn(shape, device = "cuda", generator = gen) * 3).to(dt)
        g = torch.randn(shape, device = "cuda", generator = gen).to(dt)
        for kind in KERNELS:
            key = f"{dn}|{kind}|{shape[0]}x{shape[1]}"
            try:
                h, df, de = call(kind, DW, e, g)
                res["random"][key] = {"h": sha(h), "df": sha(df), "de": sha(de),
                                      "finite": bool(torch.isfinite(h).all() and torch.isfinite(df).all() and torch.isfinite(de).all())}
                res["kernel_calls_ok"] += 1
            except Exception as ex:  # noqa: BLE001
                res["random"][key] = {"error": repr(ex)[:500]}
                res["kernel_calls_failed"] += 1
        dump()
    # overflow set
    gen = torch.Generator(device = "cuda").manual_seed(0)
    shape = (16, 4096)
    sign = lambda: torch.sign(torch.randn(shape, device = "cuda", generator = gen))  # noqa: E731
    DW = ((torch.rand(shape, device = "cuda", generator = gen) * 300 + 100) * sign()).to(dt)
    g = ((torch.rand(shape, device = "cuda", generator = gen) * 300 + 100) * sign()).to(dt)
    e = (torch.rand(shape, device = "cuda", generator = gen) * 14 - 13).to(dt)
    for kind in KERNELS:
        key = f"{dn}|{kind}"
        try:
            ref = DW.double() * g.double() * deriv64(kind, e)
            rep = ref.abs() <= torch.finfo(dt).max
            h, df, de = call(kind, DW, e, g)
            nf = ~torch.isfinite(de)
            r = {"cases_representable": int(rep.sum()), "nonfinite_de_where_ref_representable": int((nf & rep).sum()),
                 "nonfinite_de_total": int(nf.sum()), "h": sha(h), "df": sha(df), "de": sha(de)}
            big = rep & (ref.abs() > 1.0) & (e.double() >= -4) & ~nf
            if int(big.sum()):
                r["max_rel_err_e_ge_-4"] = float(((de.double() - ref).abs() / ref.abs())[big].max())
            res["overflow"][key] = r
            res["kernel_calls_ok"] += 1
        except Exception as ex:  # noqa: BLE001
            res["overflow"][key] = {"error": repr(ex)[:500]}
            res["kernel_calls_failed"] += 1
    dump()
res["stage"] = "done"
dump()
