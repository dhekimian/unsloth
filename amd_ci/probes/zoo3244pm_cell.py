#!/usr/bin/env python3
"""Kernel cell for unsloth-zoo #3244 post merge (d8abecf vs parent 0111fbae). Observes only; JSON to --out (never
stdout), rewritten after each case. Run with the state's checkout first on PYTHONPATH.

neginf: fp32 / fp16 / bf16 x _SPLIT_COLS 0 / 512 / 16384 x frozen / trainable head, shapes and _masked_bias copied
  from tests/test_fused_linear_neg_inf_bias_entropy.py (N, H, V = 37, 32, 4103). Records NaN counts in ent / logp /
  hidden grad / head grad, max abs error vs an fp64 oracle and the oracle scale max(|ref|, 1), and the max |grad| on
  masked head rows.
finite: same shapes, finite bias (and no bias), dtype x split 0 / 512 x frozen / trainable x temperature 1.0 / 0.7:
  sha256 of the raw bytes of logp, ent, hidden grad, head grad, so base and head compare bitwise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True, type = Path)
a = ap.parse_args()
res: dict = {"stage": "start", "neginf": {}, "finite": {}}


def dump():
    a.out.write_text(json.dumps(res, indent = 1, default = str), encoding = "utf-8")


dump()
try:
    import torch
    res["torch"] = torch.__version__
    res["hip"] = getattr(torch.version, "hip", None)
    res["gpu"] = torch.cuda.is_available()
    if res["gpu"]:
        p = torch.cuda.get_device_properties(0)
        res["device"] = p.name
        res["arch"] = getattr(p, "gcnArchName", None)
    try:
        import triton
        res["triton"] = triton.__version__
    except Exception as e:  # noqa: BLE001
        res["triton"] = None
        res["triton_error"] = repr(e)[:400]
    dump()
    import unsloth_zoo
    import unsloth_zoo.fused_losses.fused_linear as fl
    from unsloth_zoo.fused_losses.fused_linear import fused_linear_logprobs
    res["unsloth_zoo_file"] = unsloth_zoo.__file__
    res["fused_linear_file"] = fl.__file__
    res["has_triton_flag"] = bool(fl._HAS_TRITON)
    res["stage"] = "imported"
    dump()
except Exception as e:  # noqa: BLE001
    res["error"] = repr(e)[:800]
    res["traceback"] = traceback.format_exc()[-3000:]
    dump()
    raise SystemExit(0)

NEG = float("-inf")
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
N, H, V = 37, 32, 4103


def masked_bias(split_cols, dtype):
    b = torch.randn(V, generator = torch.Generator().manual_seed(1)) * 0.1
    b[10:1100] = NEG
    b[torch.arange(1200, V, 7)] = NEG
    if split_cols:
        b[split_cols : 2 * split_cols] = NEG
    b[-5:] = NEG
    return b.to("cuda", dtype)


def oracle(h, w, b, t, T):
    z = h.double() @ w.double().t() + b.double()
    lp = (z / T).log_softmax(-1)
    keep = torch.isfinite(z)
    lp0 = torch.where(keep, lp, torch.zeros_like(lp))
    return lp.gather(-1, t[:, None])[:, 0], -(lp0.exp() * lp0).sum(-1), keep


def nan(x):
    return None if x is None else int(torch.isnan(x).sum())


def err(x, ref):
    d = (x.double() - ref.double()).abs().max()
    return float(d)


def scale(ref):
    return max(float(ref.double().abs().max()), 1.0)


def sha(x):
    if x is None:
        return None
    t = x.detach().contiguous().cpu()
    iv = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
    return hashlib.sha256(t.view(-1).view(iv).numpy().tobytes()).hexdigest()[:24]


def setup(split, train):
    fl._SPLIT_COLS = split
    if train:
        fl._BWD_ROWS = 16
        fl._BWD_TILE_BYTES = 16 * 600 * 4
    else:
        fl._BWD_ROWS, fl._BWD_TILE_BYTES = DEF_ROWS, DEF_TILE


DEF_ROWS, DEF_TILE, DEF_SPLIT = fl._BWD_ROWS, fl._BWD_TILE_BYTES, fl._SPLIT_COLS
calls0 = dict(fl.CALLS)
res["calls_before"] = calls0
res["stage"] = "neginf"
dump()

for dn, dt in DTYPES.items():
    for split in (0, 512, 16384):
        for train in (False, True):
            key = f"{dn}|split{split}|train{train}"
            r: dict = {}
            try:
                setup(split, train)
                g = torch.Generator().manual_seed(0)
                h = torch.randn(N, H, generator = g).to("cuda", dt).requires_grad_(True)
                w = (torch.randn(V, H, generator = g) * H**-0.5 * 2).to("cuda", dt).requires_grad_(train)
                b = masked_bias(split, dt)
                kc = torch.isfinite(b).nonzero()[:, 0]
                t = kc[torch.randint(0, kc.numel(), (N,), generator = g).to("cuda")]
                tb, cb = fl.CALLS["torch"], fl.CALLS["triton"]
                logp, ent = fused_linear_logprobs(h, w, t, bias = b, temperature = 1.0, return_entropy = True,
                                                  rows_per_chunk = 8)
                coef = torch.randn(N, generator = g).to("cuda")
                (logp.sum() + (ent * coef).sum()).backward()
                torch.cuda.synchronize()
                r["torch_calls_delta"] = fl.CALLS["torch"] - tb
                r["triton_calls_delta"] = fl.CALLS["triton"] - cb
                hd = h.detach().double().requires_grad_(True)
                wd = w.detach().double().requires_grad_(train)
                rl, re, keep = oracle(hd, wd, b, t, 1.0)
                (rl.sum() + (re * coef.double()).sum()).backward()
                r.update(ent_nan = nan(ent), lp_nan = nan(logp), hgrad_nan = nan(h.grad),
                         wgrad_nan = nan(w.grad) if train else None,
                         ent_err = err(ent, re.detach()), ent_scale = scale(re.detach()),
                         lp_err = err(logp, rl.detach()), lp_scale = scale(rl.detach()),
                         hgrad_err = err(h.grad, hd.grad), hgrad_scale = scale(hd.grad))
                if train:
                    masked = ~keep[0]
                    r.update(wgrad_err = err(w.grad, wd.grad), wgrad_scale = scale(wd.grad),
                             wgrad_masked_absmax = float(w.grad[masked].double().abs().max()),
                             wgrad_masked_rows = int(masked.sum()))
            except Exception as e:  # noqa: BLE001
                r["error"] = repr(e)[:600]
                r["traceback"] = traceback.format_exc()[-1500:]
            res["neginf"][key] = r
            dump()

res["stage"] = "finite"
dump()
CELLS = []
for dn in DTYPES:
    for split in (0, 512):
        for train in (False, True):
            for T in (1.0, 0.7):
                CELLS.append((dn, split, train, T, True))
for dn in ("fp32", "bf16"):
    for split in (0, 512):
        CELLS.append((dn, split, True, 1.0, False))
for dn, split, train, T, with_bias in CELLS:
    key = f"{dn}|split{split}|train{train}|T{T}|bias{with_bias}"
    r = {}
    try:
        dt = DTYPES[dn]
        setup(split, train)
        g = torch.Generator().manual_seed(11)
        h = torch.randn(N, H, generator = g).to("cuda", dt).requires_grad_(True)
        w = (torch.randn(V, H, generator = g) * H**-0.5 * 2).to("cuda", dt).requires_grad_(train)
        b = (torch.randn(V, generator = g) * 0.1).to("cuda", dt) if with_bias else None
        t = torch.randint(0, V, (N,), generator = g).to("cuda")
        coef = torch.randn(N, generator = g).to("cuda")
        tb = fl.CALLS["torch"]
        logp, ent = fused_linear_logprobs(h, w, t, bias = b, temperature = T, return_entropy = True, rows_per_chunk = 8)
        (logp.sum() + (ent * coef).sum()).backward()
        torch.cuda.synchronize()
        r = {"logp": sha(logp), "ent": sha(ent), "hgrad": sha(h.grad), "wgrad": sha(w.grad) if train else None,
             "finite": bool(torch.isfinite(logp).all() and torch.isfinite(ent).all() and torch.isfinite(h.grad).all()),
             "torch_calls_delta": fl.CALLS["torch"] - tb}
    except Exception as e:  # noqa: BLE001
        r = {"error": repr(e)[:600], "traceback": traceback.format_exc()[-1500:]}
    res["finite"][key] = r
    dump()

fl._SPLIT_COLS, fl._BWD_ROWS, fl._BWD_TILE_BYTES = DEF_SPLIT, DEF_ROWS, DEF_TILE
res["calls_after"] = dict(fl.CALLS)
res["triton_calls"] = fl.CALLS["triton"] - calls0["triton"]
res["torch_calls"] = fl.CALLS["torch"] - calls0["torch"]
res["triton_broken"] = sorted(str(x) for x in fl._TRITON_BROKEN)
res["stage"] = "done"
dump()
