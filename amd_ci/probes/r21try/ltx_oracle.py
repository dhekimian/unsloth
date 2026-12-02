#!/usr/bin/env python3
"""LTX-2.x fused q/k RMSNorm + split RoPE kernel vs a float64 oracle on this GPU (driven by probes/r21try_probe.py).

Cases: the production widths (video 4096 / 32 heads -> 8 warps, audio 2048 / 32 heads -> 4 warps), self-attention
(shared table) and cross-attention (separate q / k tables, Sq != Sk), odd and tiny sequence lengths, with and without
the norm weight, float32 and bf16 RoPE tables, row scales 1e-3..1e3 with DC offsets and outliers. Per case: the fused
kernel's max error vs float64, the stock chain's, the kernel's pass rule (err_fused <= 1.5 * err_stock + 1e-3, finite),
bitwise share vs stock, and a negative control (fused * (1 + 2**-7)) that must fail the same rule."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--device", default = "cuda")
    a = ap.parse_args()
    obs: dict = {"cases": []}
    try:
        run(a, obs)
    except Exception:  # noqa: BLE001
        obs["error"] = traceback.format_exc()[-4000:]
    a.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


def run(a, obs: dict) -> None:
    sys.path.insert(0, str(a.tree / "studio" / "backend"))
    import core.inference  # noqa: F401
    import torch

    from core.inference import video_ltx25_qk_rope as Q

    dev = torch.device(a.device)
    obs["rocm_refused"] = bool(Q.rocm_refused(torch)) if hasattr(Q, "rocm_refused") else None
    obs["triton_available"] = Q._triton_available()

    def oracle(x, w, cos, sin, heads, eps):
        B, S, C = x.shape
        D = C // heads
        xd = x.double()
        n = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim = True) + eps)
        if w is not None:
            n = n * w.double()
        n = n.view(B, S, heads, D)
        c = cos.double().transpose(1, 2)
        s = sin.double().transpose(1, 2)
        lo, hi = n[..., : D // 2], n[..., D // 2 :]
        return torch.cat([lo * c - hi * s, hi * c + lo * s], -1)

    cases = []
    for C, heads in ((4096, 32), (2048, 32)):
        for Sq, Sk in ((6144, None), (257, None), (1, None), (126, None), (257, 126), (126, 6144)):
            for has_w in (True, False):
                for tdt in (torch.float32, torch.bfloat16):
                    cases.append((C, heads, Sq, Sk, has_w, tdt))
    for seed, (C, heads, Sq, Sk, has_w, tdt) in enumerate(cases):
        g = torch.Generator().manual_seed(100 + seed)
        D = C // heads

        def act(S):
            scale = 10.0 ** torch.randint(-3, 4, (1, S, 1), generator = g).float()
            x = torch.randn(1, S, C, generator = g) * scale + torch.randn(1, S, 1, generator = g) * scale * 0.5
            x[..., :3] *= 40
            return x.to(torch.bfloat16).to(dev)

        q = act(Sq)
        k = act(Sk or Sq)
        w = (1 + 0.2 * torch.randn(C, generator = g)).to(torch.bfloat16).to(dev) if has_w else None

        def table(S):
            ang = (torch.rand(1, S, heads, D // 2, generator = g, dtype = torch.float64) * 2 - 1) * 60
            return ang.cos().to(tdt).to(dev).swapaxes(1, 2), ang.sin().to(tdt).to(dev).swapaxes(1, 2)

        qc, qs = table(Sq)
        kc, ks = table(Sk) if Sk else (None, None)
        row = {"C": C, "heads": heads, "Sq": Sq, "Sk": Sk, "weight": has_w, "table": str(tdt).split(".")[-1]}
        try:
            sup = Q.supported(q, k, w, w, (qc, qs), None if kc is None else (kc, ks), heads)
            row["supported"] = bool(sup)
            fq, fk = Q._launch(q, k, w, w, qc, qs, kc, ks, heads, 1e-6)
            rq, rk = Q.reference_qk_norm_rope(q, k, w, w, qc, qs, kc, ks, heads, 1e-6)
            torch.cuda.synchronize(dev)
            ok = neg_ok = True
            worst = {}
            for name, f, r, x, c, s in (("q", fq, rq, q, qc, qs), ("k", fk, rk, k, kc if kc is not None else qc,
                                                                    ks if ks is not None else qs)):
                o = oracle(x, w, c, s, heads, 1e-6)
                ef = (f.double() - o).abs().max().item()
                er = (r.double() - o).abs().max().item()
                neg = (f.float() * (1 + 2 ** -7)).to(f.dtype)
                en = (neg.double() - o).abs().max().item()
                fin = bool(torch.isfinite(f).all().item())
                ok &= fin and ef <= er * 1.5 + 1e-3
                neg_ok &= en <= er * 1.5 + 1e-3
                worst[name] = {"err_fused": ef, "err_stock": er, "err_neg": en, "finite": fin,
                               "bitwise_share": float((f.reshape(-1) == r.reshape(-1)).float().mean().item())}
            row.update(passed = ok, negative_control_passed = neg_ok, detail = worst)
        except Exception as exc:  # noqa: BLE001
            row["error"] = repr(exc)[:400]
        obs["cases"].append(row)
    rows = obs["cases"]
    obs["summary"] = {
        "n": len(rows),
        "passed": sum(bool(r.get("passed")) for r in rows),
        "errors": sum("error" in r for r in rows),
        "negative_control_caught": sum(r.get("negative_control_passed") is False for r in rows),
        "min_bitwise_share": min((min(d["bitwise_share"] for d in r["detail"].values()) for r in rows
                                  if "detail" in r), default = None),
    }


if __name__ == "__main__":
    sys.exit(main())
