#!/usr/bin/env python3
"""Oracle sweep of the vendored ROCm Triton conv3d over small, edge and LTX-2.5 prebuild shapes on the GPU.

  conv3d_sweep.py --backend <tree>/studio/backend --vae-config vae/config.json --out J [--large]

Each case: random bf16 (or fp16) x / w / b, vendored conv3d vs F.conv3d in fp32 on the same values; rel L2 and max abs,
finite, shape. --large adds two launches just under int32 (outputs of 2.05e9 / 1.43e9 elements) checked on edge slices.
Stops at the first GPU fault (records it). Observes only; JSON to --out."""
import argparse
import json
import sys
import time
import traceback

O3, Z3 = (1, 1, 1), (0, 0, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required = True)
    ap.add_argument("--vae-config", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--large", action = "store_true")
    ap.add_argument("--dry-cpu", action = "store_true", help = "harness check: CPU, F.conv3d as the kernel")
    a = ap.parse_args()
    sys.path.insert(0, a.backend)
    import torch
    import torch.nn.functional as F
    import diffusers
    from core.inference import diffusion_rocm_triton_conv3d as R
    from core.inference.rocm_triton_conv3d import conv3d as K

    dev = torch.device("cuda", 0)
    if a.dry_cpu:
        from core.inference.rocm_triton_conv3d import _config
        _config.get_arch = lambda: "gfx1151"
        K._is_amd_wave32 = lambda: True
        dev = torch.device("cpu")
        torch.cuda.synchronize = lambda *a_, **k_: None
        K.conv3d = lambda x, w, b, st, pad, dil: F.conv3d(x.float(), w.float(), b.float(), stride = st,
                                                          padding = pad).to(x.dtype)
    res = {"cases": [], "fault": None}
    gen = torch.Generator(device = "cpu").manual_seed(0)

    def rnd(shape, dtype, scale = 1.0):
        return (torch.randn(shape, generator = gen) * scale).to(device = dev, dtype = dtype)

    cases = []
    # LTX-2.5 VAE prebuild specs (tiny + tuned literal inputs within int32: what prebuild() may queue).
    cfg = json.load(open(a.vae_config, encoding = "utf-8"))
    with torch.device("meta"):
        vae = diffusers.AutoencoderKLLTX2Video.from_config(cfg)
    seen = set()
    for m in vae.modules():
        if not isinstance(m, torch.nn.Conv3d):
            continue
        w = tuple(m.weight.shape)
        args = (tuple(m.stride), tuple(m.padding), tuple(m.dilation))
        shapes = list(R._tiny_inputs((1, w[1]), w, *args)) + R._literal_inputs(K, w, *args)
        for x in shapes:
            try:
                vk = R._variant_key(K, x, w, *args, torch.bfloat16, True, True, "gfx1151")
                _r, _e, big = R.plan(K, x, w, 2, *args)
            except Exception:  # noqa: BLE001
                continue
            if big > R._INT32_MAX or vk in seen:
                continue
            seen.add(vk)
            cases.append(("ltx_prebuild", x, w, args[0], args[1], torch.bfloat16, {}))
    # Small and edge shapes: odd C / K (not multiples of 64), 1-voxel inputs, H/W = 1, stride 2, N = 2, padding kinds.
    small = [
        ((1, 64, 1, 1, 1), (64, 64, 3, 3, 3), O3, O3),
        ((1, 64, 1, 1, 3), (64, 64, 3, 3, 3), O3, O3),
        ((1, 65, 3, 1, 1), (129, 65, 3, 3, 3), O3, (0, 1, 1)),
        ((1, 129, 3, 2, 5), (48, 129, 3, 3, 3), O3, (0, 1, 1)),
        ((2, 96, 4, 5, 7), (40, 96, 3, 3, 3), O3, O3),
        ((1, 128, 5, 9, 9), (64, 128, 3, 3, 3), (1, 2, 2), (0, 1, 1)),
        ((1, 64, 3, 9, 9), (64, 64, 3, 3, 3), (2, 2, 2), O3),
        ((1, 1024, 3, 1, 1), (4096, 1024, 3, 3, 3), O3, (0, 1, 1)),
        ((1, 3, 3, 8, 8), (12, 3, 3, 3, 3), O3, O3),
        ((1, 12, 3, 7, 5), (160, 12, 3, 3, 3), O3, Z3),
        ((1, 8, 1, 1, 1), (16, 8, 3, 3, 3), O3, O3),
        ((1, 48, 2, 3, 3), (48, 48, 1, 1, 1), O3, Z3),
        ((1, 65, 1, 1, 1), (3, 65, 1, 1, 1), O3, Z3),
        ((2, 1024, 2, 3, 5), (512, 1024, 1, 1, 1), O3, Z3),
        ((1, 32, 5, 6, 6), (32, 32, 3, 1, 1), (2, 1, 1), (1, 0, 0)),
        ((1, 1024, 3, 2, 2), (2048, 1024, 3, 1, 1), O3, Z3),
        ((1, 7, 4, 3, 3), (5, 7, 2, 2, 2), O3, (1, 1, 1)),
        ((1, 64, 1, 1, 1), (64, 64, 1, 3, 3), O3, (0, 1, 1)),
    ]
    for x, w, st, pad in small:
        cases.append(("edge", x, w, st, pad, torch.bfloat16, {}))
    for x, w, st, pad in small[:4]:
        cases.append(("edge_fp16", x, w, st, pad, torch.float16, {}))
    cases.append(("misaligned", (1, 64, 3, 4, 4), (64, 64, 3, 3, 3), O3, O3, torch.bfloat16, {"misaligned": True}))
    cases.append(("noncontig", (1, 64, 3, 4, 6), (64, 64, 3, 3, 3), O3, O3, torch.bfloat16, {"noncontig": True}))
    cases.append(("winograd", (1, 160, 3, 28, 28), (96, 160, 3, 3, 3), O3, O3, torch.bfloat16, {"winograd": True}))
    cases.append(("winograd", (1, 512, 3, 40, 40), (512, 512, 3, 3, 3), O3, (0, 1, 1), torch.bfloat16, {"winograd": True}))

    for kind, x_shape, w_shape, st, pad, dtype, opt in cases:
        rec = {"kind": kind, "x": list(x_shape), "w": list(w_shape), "stride": list(st), "padding": list(pad),
               "dtype": str(dtype).replace("torch.", "")}
        K.ALLOW_WINOGRAD = bool(opt.get("winograd"))
        try:
            rec["route"] = R._route_name(K, x_shape, w_shape, st, pad, O3).name
            xs = rnd(x_shape, dtype)
            if opt.get("misaligned"):
                n = xs.numel()
                buf = torch.empty(n + 8, device = dev, dtype = dtype)
                buf[1:n + 1].copy_(xs.flatten())
                xs = buf[1:n + 1].view(x_shape)
                rec["data_ptr_mod16"] = xs.data_ptr() % 16
            if opt.get("noncontig"):
                xs = xs.transpose(3, 4).contiguous().transpose(3, 4)
                rec["contiguous"] = xs.is_contiguous()
            ws = rnd(w_shape, dtype, 0.05)
            bs = rnd((w_shape[0],), dtype)
            y = K.conv3d(xs, ws, bs, st, pad, O3)
            torch.cuda.synchronize()
            ref = F.conv3d(xs.float(), ws.float(), bs.float(), stride = st, padding = pad)
            torch.cuda.synchronize()
            rec["shape_ok"] = list(y.shape) == list(ref.shape)
            rec["finite"] = bool(torch.isfinite(y).all())
            d = (y.float() - ref)
            rec["rel_l2"] = float(d.norm() / ref.norm().clamp_min(1e-12))
            rec["max_abs"] = float(d.abs().max())
            rec["ok"] = rec["shape_ok"] and rec["finite"] and rec["rel_l2"] < 1e-2
        except Exception as exc:  # noqa: BLE001
            rec["ok"] = False
            rec["exc"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            try:
                torch.ones(1, device = dev).add_(1).item()
            except Exception as exc2:  # noqa: BLE001
                res["fault"] = {"case": rec, "probe": str(exc2)[:300]}
                res["cases"].append(rec)
                break
        res["cases"].append(rec)
    K.ALLOW_WINOGRAD = False

    if a.large and res["fault"] is None:
        # Just under int32 (head and base must both run these): the last rows' element offsets are near 2**31.
        for name, x_shape, w_shape, pad, rows in (
            ("large_1x1x1", (1, 16, 1, 1000, 2000), (1024, 16, 1, 1, 1), Z3, 2),
            ("large_cblocked", (1, 64, 3, 1000, 1400), (1024, 64, 3, 3, 3), (0, 1, 1), 4),
        ):
            rec = {"kind": name, "x": list(x_shape), "w": list(w_shape), "padding": list(pad)}
            try:
                _r, _e, big = R.plan(K, x_shape, w_shape, 2, O3, pad, O3)
                rec["route"], rec["biggest"] = _r.name, big
                xs = rnd(x_shape, torch.bfloat16)
                ws = rnd(w_shape, torch.bfloat16, 0.05)
                bs = rnd((w_shape[0],), torch.bfloat16)
                t = time.perf_counter()
                y = K.conv3d(xs, ws, bs, O3, pad, O3)
                torch.cuda.synchronize()
                rec["s"] = round(time.perf_counter() - t, 3)
                rec["y_numel"] = y.numel()
                H = x_shape[3]
                errs = []
                for lo in (0, H - rows - 1):  # first and last rows (with one halo row for 3x3)
                    hi = min(H, lo + rows + 1)
                    xsl = xs[:, :, :, lo:hi, :].float()
                    ref = F.conv3d(xsl, ws.float(), bs.float(), padding = pad)
                    if pad[1]:
                        keep = slice(0, rows) if lo == 0 else slice(1, hi - lo)
                        ylo = lo if lo == 0 else lo + 1
                    else:
                        keep = slice(0, hi - lo)
                        ylo = lo
                    r = ref[:, :, :, keep, :]
                    yy = y[:, :, :, ylo:ylo + r.shape[3], :].float()
                    errs.append(float((yy - r).norm() / r.norm()))
                rec["rel_l2_edges"] = errs
                rec["ok"] = all(e < 1e-2 for e in errs) and bool(torch.isfinite(y[:, :, :, -rows:, :]).all())
                del y, xs
                torch.cuda.empty_cache()
            except Exception as exc:  # noqa: BLE001
                rec["ok"] = False
                rec["exc"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                rec["tb"] = traceback.format_exc()[-1200:]
            res["cases"].append(rec)
    res["n"] = len(res["cases"])
    res["n_ok"] = sum(1 for c in res["cases"] if c.get("ok"))
    res["routes"] = sorted({c.get("route", "?") for c in res["cases"]})
    res["worst_rel_l2"] = max((c.get("rel_l2", 0) for c in res["cases"]), default = None)
    with open(a.out, "w", encoding = "utf-8") as fh:
        json.dump(res, fh, indent = 1)
    sys.stdout.flush()
    import os
    os._exit(0)


if __name__ == "__main__":
    main()
