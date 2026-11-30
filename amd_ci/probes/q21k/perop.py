#!/usr/bin/env python3
"""Per-op child for the q21k probe: the merged Qwen-Image-2.1 fused q/k RMSNorm + RoPE + K/V pack kernel on this GPU,
with the module's ROCm gate bypassed in THIS process only (the checkout is not edited).

  1. stock: the merged kernel as shipped, through the shipped ``verdict()`` (bf16, fp16), plus ``probe_fusion``.
  2. norm search: every q21kvar variant with NORM_ONLY against ``F.rms_norm(x).to(dtype)`` on the shipped probe inputs
     (bit counts per variant, both dtypes).
  3. full check: each norm-exact variant (and stock) through the shipped ``_check`` loop (``_probe_inputs``,
     ``reference``, ``eligible``, ``launch``), for every RoPE orientation candidate; the first exact one per dtype wins.
  4. real shapes (1024^2 and 1328^2 token grids, batch 1 and 2, real Qwen-Image-2.1 RoPE tables, cached prefix and
     prefill): winner vs eager chain bit counts, fp64 error stats; device time per call of eager / compiled / fused.

Writes JSON to --out (never stdout)."""
from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--backend", required = True)
ap.add_argument("--out", required = True)
ap.add_argument("--work", required = True)
ap.add_argument("--reps", type = int, default = 30)
ap.add_argument("--tune", action = "store_true")
a = ap.parse_args()
sys.path.insert(0, a.backend)
sys.path.insert(0, str(Path(__file__).resolve().parent))
res: dict = {"phase": "start"}
outp = Path(a.out)


def save():
    outp.write_text(json.dumps(res, indent = 1, default = str), encoding = "utf-8")


def main():
    import torch
    import torch.nn.functional as F
    import triton

    import q21kvar as V
    from core.inference import diffusion_qwenimage21_qkrope as M
    from core.inference import diffusion_qwenimage21_rope as rope

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    props = torch.cuda.get_device_properties(0)
    res["env"] = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None), "triton": triton.__version__,
                  "gpu": torch.cuda.get_device_name(0), "arch": getattr(props, "gcnArchName", None),
                  "module_file": M.__file__, "is_rocm_torch": bool(M.is_rocm_torch(torch)),
                  "warp_size": getattr(props, "warp_size", None), "python": sys.version.split()[0]}
    try:
        from triton.language.extra import libdevice as LD
        res["env"]["libdevice"] = {n: hasattr(LD, n) for n in ("rsqrt", "div_rn", "add_rn", "mul_rn", "fma")}
    except Exception as exc:  # noqa: BLE001
        res["env"]["libdevice"] = repr(exc)[:200]
    res["env"]["fused_rms_norm_op"] = hasattr(torch.ops.aten, "_fused_rms_norm")
    # the shipped gates, untouched, first
    res["shipped_gate"] = {"install_modules_rocm_refused": bool(M.is_rocm_torch(torch))}
    M.is_rocm_torch = lambda _t: False  # probe-only bypass of the module's ROCm gate (this process only)
    t = time.perf_counter()
    res["probe_fusion"] = rope.probe_fusion(dev)
    res["probe_fusion_s"] = round(time.perf_counter() - t, 3)
    save()

    # ---------------------------------------------------------------- 1. stock kernel via the shipped verdict()
    res["stock"] = {}
    for dt in (torch.bfloat16, torch.float16):
        t = time.perf_counter()
        try:
            v = M.verdict(dev, dt)
        except Exception as exc:  # noqa: BLE001
            v = {"exact": False, "why": f"raised {type(exc).__name__}: {exc}"[:600]}
        res["stock"][str(dt)] = {"verdict": v, "s": round(time.perf_counter() - t, 2)}
        save()
    # stock compile error in full (the verdict truncates at 200 chars)
    try:
        k = V.launcher(M.__file__, {"stock": True}, a.work)
        q = torch.randn(1, 4, 2, 128, device = dev, dtype = torch.bfloat16)
        fr = torch.polar(torch.ones(4, 64, device = dev), torch.rand(4, 64, device = dev))
        k_ = M._kernel
        M._kernel = lambda: k
        try:
            M.launch(q, q.clone(), q.clone(), torch.ones(128, device = dev, dtype = q.dtype),
                     torch.ones(128, device = dev, dtype = q.dtype), torch.view_as_real(fr), None, None, 1e-6, 1e-6,
                     ("x", "x"))
            res["stock_launch"] = "ok"
        finally:
            M._kernel = k_
    except Exception as exc:  # noqa: BLE001
        res["stock_launch"] = f"{type(exc).__name__}: {exc}"[-3000:]
    save()

    # ---------------------------------------------------------------- 2. norm-only search
    def norm_bits(spec, dt):
        L = V.launcher(M.__file__, spec, a.work, norm_only = True)
        k_ = M._kernel
        M._kernel = lambda: L
        try:
            bad = total = 0
            for seed in (11, 12, 13):
                for q, k, v, wq, wk, freqs, ck, cv, eps in M._probe_inputs(dev, dt, seed):
                    got = M.launch(q, k, v, wq, wk, torch.view_as_real(freqs), ck, cv, eps, eps, ("x", "x"))
                    rq = F.rms_norm(q, (128,), wq, eps).to(dt)
                    rk = F.rms_norm(k, (128,), wk, eps).to(dt)
                    T = ck.shape[1] if ck is not None else 0
                    bad += int((got[0] != rq).sum()) + int((got[1][:, T:] != rk).sum())
                    total += rq.numel() + rk.numel()
            return {"bad": bad, "n": total}
        finally:
            M._kernel = k_

    specs = [dict(acc = acc, red = red, norm = norm, rsq = rsq, rope = "fma")
             for acc, red, norm, rsq in itertools.product(
                 ["fma", "rn_asm", "rn_nofuse"], ["sum", "down", "up", "down64", "seq"], ["fused", "comp"],
                 ["lib", "sqrt", "math"])]
    res["norm_search"] = []
    deadline = time.time() + 1500
    for spec in specs:
        if time.time() > deadline:
            res["norm_search_truncated"] = True
            break
        row = {"name": V.name_of(spec), "spec": spec}
        for dt in (torch.bfloat16, torch.float16):
            try:
                row[str(dt)] = norm_bits(spec, dt)
            except Exception as exc:  # noqa: BLE001
                row[str(dt)] = {"error": f"{type(exc).__name__}: {exc}"[-400:]}
        res["norm_search"].append(row)
        save()

    # ---------------------------------------------------------------- 3. full shipped check per candidate
    def full_check(spec, dt, fusion):
        L = V.launcher(M.__file__, spec, a.work)
        k_ = M._kernel
        M._kernel = lambda: L
        try:
            worst = None
            for seed in (11, 12, 13):
                for q, k, v, wq, wk, freqs, ck, cv, eps in M._probe_inputs(dev, dt, seed):
                    if not M.eligible(q, k, v, wq, wk, freqs, ck, cv):
                        return {"exact": False, "why": "probe layout not eligible"}
                    ref = M.reference(q, k, v, wq, wk, freqs, ck, cv, eps, eps)
                    got = M.launch(q, k, v, wq, wk, torch.view_as_real(freqs), ck, cv, eps, eps, fusion)
                    for name, x, y in zip("qkv", got, ref):
                        if tuple(x.shape) != tuple(y.shape) or not torch.equal(x, y):
                            nb = int((x != y).sum()) if x.shape == y.shape else -1
                            worst = worst or {"exact": False, "why": f"{name} differs (seed {seed}): {nb} elements"}
            return worst or {"exact": True}
        finally:
            M._kernel = k_

    fusions = [tuple(res["probe_fusion"])] if res["probe_fusion"] else []
    fusions += [f for f in (("x", "x"), ("x", "s"), ("s", "x"), ("s", "s")) if f not in fusions]
    res["full"] = []
    res["winner"] = {}
    cands = []
    for row in res["norm_search"]:
        for dt in ("torch.bfloat16", "torch.float16"):
            r = row.get(dt) or {}
            if r.get("bad") == 0 and row["spec"] not in cands:
                cands.append(row["spec"])
    for spec in cands[:12]:
        for rope_mode in ("fma", "n"):
            s2 = dict(spec, rope = rope_mode)
            for fusion in (fusions if rope_mode == "fma" else [("x", "x")]):
                ent = {"name": V.name_of(s2), "spec": s2, "fusion": fusion}
                for dt in (torch.bfloat16, torch.float16):
                    try:
                        ent[str(dt)] = full_check(s2, dt, fusion)
                    except Exception as exc:  # noqa: BLE001
                        ent[str(dt)] = {"exact": False, "why": f"raised {type(exc).__name__}: {exc}"[-400:]}
                    if ent[str(dt)].get("exact") and str(dt) not in res["winner"]:
                        res["winner"][str(dt)] = {"spec": s2, "fusion": list(fusion)}
                res["full"].append(ent)
                save()
            if len(res["winner"]) == 2:
                break
        if len(res["winner"]) == 2:
            break
    win = res["winner"].get("torch.bfloat16")
    if not win:
        res["phase"] = "no_bitwise_winner"
        return

    # ---------------------------------------------------------------- 4. real shapes + timing with the bf16 winner
    spec, fusion = win["spec"], tuple(win["fusion"])
    Lw = V.launcher(M.__file__, spec, a.work)
    M._kernel = lambda: Lw
    M._fusion_for = lambda _d: fusion
    M._VERDICTS.clear()
    for dt in (torch.bfloat16, torch.float16):
        t = time.perf_counter()
        res.setdefault("winner_verdict", {})[str(dt)] = {"verdict": M.verdict(dev, dt),
                                                          "s": round(time.perf_counter() - t, 2)}
    M.register_ops()
    save()
    H, D, EPS = 32, 128, 1e-6
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Rope

    def inputs(B, S, T, seed, dtype):
        g = torch.Generator(device = "cpu").manual_seed(seed)
        qkv = torch.randn(B, S, 3, H, D, generator = g)
        sc = torch.exp(torch.randn(1, 1, 3, H, 1, generator = g) * 1.2)
        qkv = qkv * sc + torch.randn(1, 1, 3, H, D, generator = g) * 0.3 * sc
        qkv = qkv.flatten(2).to(dtype).to(dev)
        wq = (1 + 0.3 * torch.randn(D, generator = g)).to(dtype).to(dev)
        wk = (1 + 0.3 * torch.randn(D, generator = g)).to(dtype).to(dev)
        r = QwenImage21Rope(10000, [16, 56, 56])
        side = int(round(S ** 0.5))
        mask = torch.zeros(T + S, dtype = torch.bool)
        mask[T:] = True
        freqs = r([(1, side, S // side)], mask, dev)[T:]
        ck = (torch.randn(B, T, H, D, generator = g) * 2).to(dtype).to(dev)
        cv = torch.randn(B, T, H, D, generator = g).to(dtype).to(dev)
        return qkv, wq, wk, freqs, ck, cv

    def split(qkv):
        q, k, v = qkv.chunk(3, dim = -1)
        return tuple(t.unflatten(-1, (H, D)) for t in (q, k, v))

    def eager_pack(qkv, wq, wk, freqs, ck, cv):
        q, k, v = split(qkv)
        return M.reference(q, k, v, wq, wk, freqs, ck, cv, EPS, EPS)

    def eager_qk(qkv, wq, wk, freqs):
        q, k, v = split(qkv)
        return M.reference(q, k, v, wq, wk, freqs, None, None, EPS, EPS)[:2]

    def fused_pack(qkv, wq, wk, freqs, ck, cv):
        q, k, v = split(qkv)
        return torch.ops.unsloth_q21.qk_norm_rope_pack(q, k, v, wq, wk, torch.view_as_real(freqs), ck, cv, EPS, EPS)

    def fused_qk(qkv, wq, wk, freqs):
        q, k, v = split(qkv)
        return torch.ops.unsloth_q21.qk_norm_rope(q, k, wq, wk, torch.view_as_real(freqs), EPS, EPS)

    def fp64_ref(qkv, wq, wk, freqs):
        q, k, _ = split(qkv)
        out = []
        f = freqs.to(torch.complex128).unsqueeze(1)
        for x, w in ((q, wq), (k, wk)):
            xd = x.double()
            n = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim = True) + EPS) * w.double()
            out.append(torch.view_as_real(torch.view_as_complex(n.unflatten(-1, (-1, 2)).contiguous()) * f).flatten(3))
        return out

    def err(got, ref):
        e = (got.double() - ref).abs()
        return {"mean_abs": float(e.mean()), "max_abs": float(e.max()),
                "not_correctly_rounded": int((got != ref.to(got.dtype)).sum())}

    def dev_ms(fn, args, reps):
        for _ in range(3):
            fn(*args)
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            s, e = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
            s.record()
            fn(*args)
            e.record()
            e.synchronize()
            ts.append(s.elapsed_time(e))
        return {"median_ms": round(statistics.median(ts), 4), "min_ms": round(min(ts), 4),
                "p90_ms": round(sorted(ts)[int(0.9 * len(ts))], 4)}

    try:
        from torch._inductor import config as ind
        ind.emulate_precision_casts = True
    except Exception:  # noqa: BLE001
        pass
    res["shapes"] = []
    for B, S, T in [(1, 4096, 211), (1, 4096, 60), (2, 4096, 211), (1, 6889, 211), (2, 6889, 60)]:
        row = {"B": B, "S": S, "T": T}
        for dt in (torch.bfloat16, torch.float16):
            args = inputs(B, S, T, B * 7 + T, dt)
            qkv, wq, wk, freqs, ck, cv = args
            e = eager_pack(*args)
            s0 = dict(M.STATS)
            f = fused_pack(*args)
            eq = eager_qk(qkv, wq, wk, freqs)
            fq = fused_qk(qkv, wq, wk, freqs)
            row[f"{dt}_stats"] = {k: M.STATS[k] - s0[k] for k in s0}
            row[f"{dt}_pack_bitdiff"] = {n: int((x != y).sum()) for n, x, y in zip("qkv", f, e)}
            row[f"{dt}_prefill_bitdiff"] = {n: int((x != y).sum()) for n, x, y in zip("qk", fq, eq)}
            if dt == torch.bfloat16:
                ref64 = fp64_ref(qkv, wq, wk, freqs)
                row["err_q"] = {"eager": err(e[0], ref64[0]), "fused": err(f[0], ref64[0])}
                tim = {}
                tim["eager"] = dev_ms(eager_pack, args, a.reps)
                tim["fused"] = dev_ms(fused_pack, args, a.reps)
                try:
                    torch._dynamo.reset()
                    comp = torch.compile(eager_pack, dynamic = True)
                    torch._dynamo.mark_dynamic(ck, 1)
                    torch._dynamo.mark_dynamic(cv, 1)
                    c = comp(*args)
                    row["compiled_vs_eager_bitdiff"] = {n: int((x != y).sum()) for n, x, y in zip("qkv", c, e)}
                    row["err_q"]["compiled"] = err(c[0], ref64[0])
                    tim["compiled"] = dev_ms(comp, args, a.reps)
                except Exception as exc:  # noqa: BLE001
                    tim["compiled"] = {"error": f"{type(exc).__name__}: {exc}"[-600:]}
                row["timing"] = tim
            del args, e, f, eq, fq
            torch.cuda.empty_cache()
        res["shapes"].append(row)
        save()
    res["stats"] = M.engagement_stats()
    save()
    if a.tune:
        # fp16 diagnostic: where the best norm variant misses F.rms_norm (subnormal outputs?)
        try:
            L = V.launcher(M.__file__, spec, a.work, norm_only = True)
            M._kernel = lambda: L
            diag = []
            for seed in (11, 12, 13):
                for q, k, v, wq, wk, freqs, ck, cv, eps in M._probe_inputs(dev, torch.float16, seed):
                    got = M.launch(q, k, v, wq, wk, torch.view_as_real(freqs), ck, cv, eps, eps, fusion)
                    rq = F.rms_norm(q, (128,), wq, eps).to(torch.float16)
                    bad = (got[0] != rq).nonzero()
                    for idx in bad[:8].tolist():
                        g_, r_ = float(got[0][tuple(idx)]), float(rq[tuple(idx)])
                        row_x = q[tuple(idx[:-1])].float()
                        diag.append({"got": g_, "ref": r_, "ulps": None if r_ == 0 else abs(g_ - r_) / max(abs(r_), 1e-30),
                                     "ref_subnormal": abs(r_) < 6.104e-05, "row_rms": float(row_x.pow(2).mean().sqrt()),
                                     "x": float(row_x[idx[-1]]), "w": float(wq[idx[-1]]), "eps": eps})
                    res.setdefault("fp16_bad_total", 0)
                    res["fp16_bad_total"] += int(bad.shape[0])
            res["fp16_diag"] = diag[:40]
        except Exception as exc:  # noqa: BLE001
            res["fp16_diag"] = f"{type(exc).__name__}: {exc}"[-600:]
        M._kernel = lambda: Lw
        save()
        # launch-config sweep (ROWS x num_warps) on the real 1024^2 / 1328^2 shapes: exactness + device time
        res["tune"] = []
        for B, S, T in [(1, 4096, 211), (2, 6889, 60)]:
            args = inputs(B, S, T, B * 7 + T, torch.bfloat16)
            qkv, wq, wk, freqs, ck, cv = args
            q, k, v = split(qkv)
            e = M.reference(q, k, v, wq, wk, freqs, ck, cv, EPS, EPS)
            fr = torch.view_as_real(freqs)
            try:
                torch._dynamo.reset()
                comp = torch.compile(eager_pack, dynamic = True)
                comp_ms = dev_ms(comp, args, a.reps)["median_ms"]
            except Exception as exc:  # noqa: BLE001
                comp_ms = None
            eager_ms = dev_ms(eager_pack, args, a.reps)["median_ms"]
            for rows, warps in itertools.product((4, 8, 16, 32, 64), (1, 2, 4, 8)):
                row = {"B": B, "S": S, "T": T, "rows": rows, "warps": warps, "compiled_ms": comp_ms, "eager_ms": eager_ms}
                try:
                    fn = lambda *_x, r=rows, w=warps: M.launch(q, k, v, wq, wk, fr, ck, cv, EPS, EPS, fusion, rows = r, warps = w)
                    got = fn()
                    row["bitdiff"] = sum(int((x != y).sum()) for x, y in zip(got, e))
                    row.update(dev_ms(fn, (), a.reps))
                except Exception as exc:  # noqa: BLE001
                    row["error"] = f"{type(exc).__name__}: {exc}"[-300:]
                res["tune"].append(row)
                save()
            del args, e
            torch.cuda.empty_cache()
        ok = [r for r in res["tune"] if r.get("bitdiff") == 0 and r["S"] == 4096 and r.get("median_ms")]
        if ok:
            best = min(ok, key = lambda r: r["median_ms"])
            res["tune_best"] = {"rows": best["rows"], "warps": best["warps"], "median_ms": best["median_ms"],
                                "compiled_ms": best["compiled_ms"], "eager_ms": best["eager_ms"]}
    res["phase"] = "done"


try:
    main()
except Exception:  # noqa: BLE001
    res["error"] = traceback.format_exc()[-4000:]
save()
os._exit(0)
