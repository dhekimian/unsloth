#!/usr/bin/env python3
"""q/k/v layout for Studio's ROCm image attention (bf16, head dim 128, batch 1, non-causal), this gfx1151.

Attention-only arms (inputs: [B, S, H, D] views of a [B, S, H*D] row, as a diffusers processor holds them after
qk-norm + RoPE; every arm ends with the processor's ``flatten(2, 3)`` of the output, copies INCLUDED in the timing):
  stock        diffusers native backend unwrapped (strided q/k/v)
  base         Studio main: k/v copied to heads-major, q strided
  qkv_copy     q/k/v all copied to heads-major (the proposed change)
  head         dispatch_attention_fn through the checkout's installed native wrapper (engagement: q contiguous?)
  sdpa_bhsd    SDPA on already heads-major q/k/v, no copies (lower bound, not reachable without a copy somewhere)
Projection-included arms (x [B, S, C] -> q/k/v linear -> RMSNorm(q, k) -> RoPE -> attention -> flatten):
  p_base / p_qcopy     the two layouts above, eager
  p_bhsd               per-head batched matmul writes q/k/v heads-major directly (no copy anywhere), norm + RoPE there
  c_base / c_qcopy     torch.compile of p_base / p_qcopy (inductor may fuse the copy into the norm / RoPE kernel)
Outputs compared (torch.equal, max abs) within each group against its first arm. Timing interleaved, rotating order,
each sample = --inner calls between two events, median of --reps. JSON written after every shape.

  python layout_bench.py --backend <checkout>/studio/backend --out layout.json [--engage-only]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

# (label, heads, tokens, compiled arms)
SHAPES = (
    ("FLUX.3 klein 1024^2 (4096+256)", 24, 4352, True),
    ("Qwen-Image-2.1 1024^2 (4096+128)", 32, 4224, True),
    ("FLUX.2 klein 4B 1024^2 (4096+512)", 24, 4608, False),
    ("Z-Image-Turbo 1024^2 (4096+128)", 30, 4224, False),
    ("Qwen-Image-2.1 768^2 (2304+128)", 32, 2432, False),
    ("FLUX.3 klein 768^2 (2304+256)", 24, 2560, False),
    ("FLUX.3 klein 512^2 (1024+256)", 24, 1280, False),
    ("Qwen-Image-2.1 512^2 (1024+128)", 32, 1152, False),
)
D = 128
if os.environ.get("RL_SMOKE"):
    SHAPES = (("smoke", 4, 640, True), ("smoke short", 4, 256, False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--reps", type = int, default = 9)
    ap.add_argument("--inner", type = int, default = 5)
    ap.add_argument("--engage-only", action = "store_true")
    ap.add_argument("--no-compile", action = "store_true")
    a = ap.parse_args()
    out = Path(a.out)
    rec: dict = {"shapes": [], "platform": sys.platform}

    def save():
        out.write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")

    sys.path.insert(0, a.backend)
    import torch
    import torch.nn.functional as F

    rec["torch"] = torch.__version__
    rec["hip"] = getattr(torch.version, "hip", None)
    cpu = bool(os.environ.get("RL_SMOKE_CPU"))  # logic smoke only (no GPU): CPU tensors, wall-clock timing
    if not cpu:
        props = torch.cuda.get_device_properties(0)
        rec["arch"] = (getattr(props, "gcnArchName", "") or "").split(":")[0]
        rec["l2"] = int(getattr(props, "L2_cache_size", 0) or 0)
    dev = torch.device("cpu") if cpu else torch.device("cuda", 0)
    dt = torch.bfloat16
    sync = (lambda: None) if cpu else torch.cuda.synchronize

    class _Ev:
        def record(self):
            self.t = time.perf_counter()

        def elapsed_time(self, other):
            return (other.t - self.t) * 1e3

    event = _Ev if cpu else (lambda: torch.cuda.Event(enable_timing = True))

    from types import SimpleNamespace

    from core.inference import diffusion_attention as da
    from diffusers.models.attention_dispatch import (
        AttentionBackendName,
        _AttentionBackendRegistry,
        dispatch_attention_fn,
    )

    target = SimpleNamespace(device = dev.type, torch_device = str(dev) if cpu else "cuda:0", ordinal = 0, dtype = dt)
    rec["engaged"] = da.apply_attention_backend(SimpleNamespace(), None, target = target)
    wrapped = _AttentionBackendRegistry._backends[AttentionBackendName.NATIVE]
    rec["wrapper"] = bool(getattr(wrapped, "_unsloth_rocm_contiguous_kv", False))
    rec["q_floor"] = dict(getattr(da, "_ROCM_CONTIGUOUS_Q_FLOOR", {}) or {})
    native = getattr(wrapped, "__wrapped__", wrapped)
    hm = da._heads_major

    # engagement: which layouts the checkout's dispatch hands SDPA
    seen: list = []
    real_sdpa = F.scaled_dot_product_attention

    def spy(*args, **kwargs):
        q = kwargs.get("query", args[0] if args else None)
        k = kwargs.get("key", args[1] if len(args) > 1 else None)
        seen.append((bool(q.is_contiguous()), bool(k.is_contiguous())))
        return real_sdpa(*args, **kwargs)

    eng = {}
    F.scaled_dot_product_attention = spy
    try:
        for S in (4352, 2560, 2559, 1280):
            q, k, v = (torch.randn(1, S, 24 * D, device = dev, dtype = dt).view(1, S, 24, D) for _ in range(3))
            seen.clear()
            with torch.no_grad():
                dispatch_attention_fn(q, k, v)
            eng[str(S)] = {"q_contig": seen[-1][0], "k_contig": seen[-1][1]} if seen else "sdpa not called"
            del q, k, v
    finally:
        F.scaled_dot_product_attention = real_sdpa
    rec["engagement"] = eng
    save()
    if a.engage_only:
        rec["done"] = True
        save()
        return 0

    def rope_tables(S):
        pos = torch.arange(S, device = dev, dtype = torch.float32)[:, None]
        inv = 1.0 / (10000 ** (torch.arange(0, D, 2, device = dev, dtype = torch.float32) / D))
        ang = torch.cat([pos * inv, pos * inv], dim = -1)
        return ang.cos().to(dt), ang.sin().to(dt)

    def rope(x, cos, sin, seq_dim):
        # cos / sin [S, D] broadcast on the sequence dim of x ([B, S, H, D] -> seq_dim 1, [B, H, S, D] -> 2)
        if seq_dim == 1:
            c, s_ = cos[None, :, None, :], sin[None, :, None, :]
        else:
            c, s_ = cos[None, None], sin[None, None]
        x1, x2 = x.chunk(2, dim = -1)
        return x * c + torch.cat((-x2, x1), dim = -1) * s_

    for label, H, S, do_compile in SHAPES:
        row: dict = {"label": label, "H": H, "S": S, "D": D, "groups": {}}
        try:
            g = torch.Generator(device = dev).manual_seed(1000 + H + S)
            C = H * D
            q, k, v = (torch.randn(1, S, C, device = dev, dtype = dt, generator = g).view(1, S, H, D)
                       for _ in range(3))
            qh, kh, vh = (t.permute(0, 2, 1, 3).contiguous() for t in (q, k, v))
            x = torch.randn(1, S, C, device = dev, dtype = dt, generator = g)
            W = [torch.randn(C, C, device = dev, dtype = dt, generator = g) * (C ** -0.5) for _ in range(3)]
            Wh = [w.view(H, D, C).transpose(1, 2).contiguous() for w in W]  # [H, C, D]
            nq = torch.ones(D, device = dev, dtype = dt)
            nk = torch.ones(D, device = dev, dtype = dt)
            cos, sin = rope_tables(S)

            def p_prep():
                qq, kk, vv = (F.linear(x, w).unflatten(-1, (H, D)) for w in W)
                qq = rope(F.rms_norm(qq, (D,), nq, 1e-6), cos, sin, 1)
                kk = rope(F.rms_norm(kk, (D,), nk, 1e-6), cos, sin, 1)
                return qq, kk, vv

            def p_base():
                qq, kk, vv = p_prep()
                return native(qq, hm(kk), hm(vv)).flatten(2, 3)

            def p_qcopy():
                qq, kk, vv = p_prep()
                return native(hm(qq), hm(kk), hm(vv)).flatten(2, 3)

            def p_bhsd():
                qq, kk, vv = (torch.matmul(x[:, None], w) for w in Wh)  # [1, H, S, D]
                qq = rope(F.rms_norm(qq, (D,), nq, 1e-6), cos, sin, 2)
                kk = rope(F.rms_norm(kk, (D,), nk, 1e-6), cos, sin, 2)
                return F.scaled_dot_product_attention(qq, kk, vv).permute(0, 2, 1, 3).flatten(2, 3)

            groups = {
                "attn": {
                    "stock": lambda: native(q, k, v).flatten(2, 3),
                    "base": lambda: native(q, hm(k), hm(v)).flatten(2, 3),
                    "qkv_copy": lambda: native(hm(q), hm(k), hm(v)).flatten(2, 3),
                    "head": lambda: dispatch_attention_fn(q, k, v).flatten(2, 3),
                    "sdpa_bhsd": lambda: F.scaled_dot_product_attention(qh, kh, vh).permute(0, 2, 1, 3).flatten(2, 3),
                },
                "proj": {"p_base": p_base, "p_qcopy": p_qcopy, "p_bhsd": p_bhsd},
            }
            if do_compile and not a.no_compile:
                for nm, fn in (("c_base", p_base), ("c_qcopy", p_qcopy)):
                    try:
                        t0 = time.perf_counter()
                        cf = torch.compile(fn, dynamic = False)
                        with torch.no_grad():
                            cf()
                        sync()
                        row[f"{nm}_compile_s"] = round(time.perf_counter() - t0, 1)
                        groups["proj"][nm] = cf
                    except Exception as exc:  # noqa: BLE001
                        row[f"{nm}_error"] = repr(exc)[:600]
            with torch.no_grad():
                for gname, arms in groups.items():
                    grp: dict = {"arms": {}, "acc": {}}
                    outs = {}
                    for nm, fn in list(arms.items()):
                        try:
                            outs[nm] = fn().clone()
                            sync()
                        except Exception as exc:  # noqa: BLE001
                            grp["arms"][nm] = {"error": repr(exc)[:400]}
                            arms.pop(nm)
                    ref_nm = next((n for n in ("base", "p_base") if n in outs), next(iter(outs), None))
                    for nm, o in outs.items():
                        d = (o.float() - outs[ref_nm].float()).abs()
                        grp["acc"][nm] = {"vs": ref_nm, "equal": bool(torch.equal(o, outs[ref_nm])),
                                          "max_abs": float(d.max()), "finite": bool(torch.isfinite(o).all())}
                    del outs
                    names = list(arms)
                    times = {nm: [] for nm in names}
                    for nm in names:
                        for _ in range(2):
                            arms[nm]()
                    sync()
                    for rep in range(a.reps):
                        order = names[rep % len(names):] + names[:rep % len(names)]
                        for nm in order:
                            s, e = event(), event()
                            sync()
                            s.record()
                            for _ in range(a.inner):
                                arms[nm]()
                            e.record()
                            sync()
                            times[nm].append(s.elapsed_time(e) / a.inner)
                    for nm, ts in times.items():
                        med = statistics.median(ts)
                        grp["arms"][nm] = {"ms": round(med, 4), "min": round(min(ts), 4), "max": round(max(ts), 4),
                                           "spread": round((max(ts) - min(ts)) / med, 4)}
                    row["groups"][gname] = grp
                    rec_tmp = rec["shapes"] + [row]
                    out.write_text(json.dumps(dict(rec, shapes = rec_tmp), indent = 1, default = str),
                                   encoding = "utf-8")
            del q, k, v, qh, kh, vh, x, W, Wh, groups
            if not cpu:
                torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            row["error"] = repr(exc)[:600]
            row["traceback"] = traceback.format_exc()[-2500:]
        rec["shapes"].append(row)
        save()
        print("SHAPE", json.dumps({"label": label, "groups": {g: {n: v.get("ms") for n, v in r["arms"].items()}
                                                                for g, r in row["groups"].items()},
                                   "error": row.get("error")}), flush = True)
    rec["done"] = True
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
