#!/usr/bin/env python3
"""One state's fp8 cell (unsloth PR 20798): record _FP8_RN_CAST / torch.version.hip as unsloth.kernels.fp8 sees
them, then run act_quant on the GPU and compare its e4m3 bytes with torch's own `.to(torch.float8_e4m3fn)`.
Observes only; JSON via --out. Runs with the state's checkout first on PYTHONPATH."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path


def tie_band_values(torch):
    codes = torch.arange(128, dtype = torch.uint8)
    vals = codes.view(torch.float8_e4m3fn).double()
    vals = vals[torch.isfinite(vals)]
    mids = ((vals[:-1] + vals[1:]) / 2).float()
    ulp = torch.nextafter(mids, torch.full_like(mids, float("inf"))) - mids
    steps = torch.cat([torch.arange(-4, 5), torch.arange(5, 8192, 37), torch.tensor([8191, 8192])]).float()
    v = (mids[:, None] + steps[None, :] * ulp[:, None]).reshape(-1)
    v = v[v.abs() <= 448]
    return torch.cat([v, -v])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True, type = Path)
    a = ap.parse_args()
    res: dict = {"stage": "start"}

    def dump():
        a.out.write_text(json.dumps(res, indent = 2, default = str), encoding = "utf-8")

    try:
        import torch
        res.update(torch = torch.__version__, hip = torch.version.hip, cuda = torch.version.cuda,
                   cuda_available = torch.cuda.is_available())
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            res.update(device = p.name, arch = getattr(p, "gcnArchName", None))
        try:
            import triton
            res["triton"] = triton.__version__
        except Exception as e:  # noqa: BLE001
            res["triton"] = "import failed: " + repr(e)[:200]
        res["stage"] = "import"
        dump()
        import unsloth  # noqa: F401  (import order: unsloth first)
        import unsloth.kernels.fp8 as fp8
        res["unsloth_file"] = unsloth.__file__
        res["fp8_file"] = fp8.__file__
        res["FP8_RN_CAST"] = bool(fp8._FP8_RN_CAST)
        try:
            from unsloth.rocm_build import is_rocm_torch
            res["is_rocm_torch"] = bool(is_rocm_torch(torch))
        except Exception as e:  # noqa: BLE001
            res["is_rocm_torch"] = "unavailable: " + repr(e)[:200]
        res["stage"] = "imported"
        dump()
        if not torch.cuda.is_available():
            res["stage"] = "done"
            res["act_quant"] = {"skipped": "no GPU"}
            dump()
            return 0
        res["rn_cast_for_cuda_tensor"] = bool(fp8._fp8_rn_cast(torch.empty(1, device = "cuda")))
        aq: dict = {}
        res["act_quant"] = aq
        try:
            # Tie band: column 0 = 448 so each 128-block scale is exactly 1 and the kernel stores x itself.
            v = tie_band_values(torch)
            per_row = 127
            rows = -(-v.numel() // per_row)
            body = torch.zeros(rows * per_row)
            body[: v.numel()] = v
            x = torch.cat([torch.full((rows, 1), 448.0), body.view(rows, per_row)], dim = 1)
            y, s = fp8.act_quant(x.cuda(), 128)
            torch.cuda.synchronize()
            got = y.view(torch.uint8).cpu()[:, 1:].reshape(-1)[: v.numel()]
            want = v.to(torch.float8_e4m3fn).view(torch.uint8)
            want_gpu = v.cuda().to(torch.float8_e4m3fn).view(torch.uint8).cpu()
            bad = (got != want)
            aq["tie_band"] = {"n": int(v.numel()), "scales_all_one": bool(torch.all(s == 1).item()),
                              "mismatch_vs_torch_cpu_cast": int(bad.sum().item()),
                              "mismatch_vs_torch_gpu_cast": int((got != want_gpu).sum().item()),
                              "torch_cpu_vs_gpu_cast_mismatch": int((want != want_gpu).sum().item()),
                              "examples": [{"x": float(v[i]), "got": int(got[i]), "want": int(want[i])}
                                           for i in bad.nonzero().flatten()[:8].tolist()]}
            # Random activations with real scales: compare to torch's cast of x / s.
            g = torch.Generator().manual_seed(0)
            xr = (torch.randn(64, 1024, generator = g) * 3).to(torch.bfloat16)
            yr, sr = fp8.act_quant(xr.cuda(), 128)
            torch.cuda.synchronize()
            ref_s = xr.float().view(64, 8, 128).abs().amax(-1) / 448.0
            ref = (xr.float().view(64, 8, 128) / sr.cpu()[..., None]).to(torch.float8_e4m3fn).view(torch.uint8)
            gotr = yr.view(torch.uint8).cpu().view(64, 8, 128)
            aq["random_bf16"] = {"n": int(gotr.numel()),
                                 "scale_max_rel_err": float(((sr.cpu() - ref_s).abs() / ref_s).max().item()),
                                 "mismatch_vs_torch_cast": int((gotr != ref).sum().item())}
            aq["ran"] = True
        except Exception as e:  # noqa: BLE001
            aq["ran"] = False
            aq["error"] = repr(e)[:500]
            aq["traceback"] = traceback.format_exc()[-3000:]
        res["stage"] = "done"
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)[:500]
        res["traceback"] = traceback.format_exc()[-3000:]
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
