#!/usr/bin/env python3
"""Step 0 of carbon2#1: Studio's FLUX.2 klein VAE decode vs thenoise's strip-fused decoder, same real latents, one
process, Studio's own venv.

Studio is loaded through its own DiffusionBackend at defaults; renders at 1024^2 and 2048^2 (4 steps) capture the exact
latent Studio hands pipe.vae.decode and the decode seconds inside the render. Then, per resolution, on that latent:
  A  pipe.vae.decode as Studio installed it (whatever dtype / patches Studio put on it)
  B  thenoise _Decoder (fp16, fused strips via comfy_kitchen HIP ops) carrying the same decoder weights
  R  fresh fp32 diffusers copy of the same VAE (plain), the reference for both
Timing: 1 untimed + 2 warm calls each, then N rounds alternating A/B order; median, spread, peak allocated delta.
PSNR on the clamped [-1, 1] output (peak-to-peak 2), plus uint8 PSNR / md5. Engagement: comfy_kitchen call counters
and backend choices per B decode, and the top device kernels of one A and one B decode (profiler).

  decode_arm.py --root <tree>/studio/backend --model REPO --out DIR --tag T --ck <dir holding comfy_kitchen> --rounds 7
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPT = "a red fox sitting in fresh snow at golden hour, detailed fur, shallow depth of field"
SEED = 20261125


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required = True)
    ap.add_argument("--model", required = True)
    ap.add_argument("--tag", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--ck", required = True)
    ap.add_argument("--res", default = "1024,2048")
    ap.add_argument("--steps", type = int, default = 4)
    ap.add_argument("--rounds", type = int, default = 7)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents = True, exist_ok = True)
    rec: dict = {"tag": a.tag, "verdict": "running", "root": a.root, "model": a.model, "res": {}, "renders": [],
                 "env": {k: os.environ.get(k) for k in ("MIOPEN_FIND_MODE", "MIOPEN_USER_DB_PATH",
                                                        "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "PYTORCH_TUNABLEOP_ENABLED")}}
    recp = out / f"{a.tag}.json"

    def save():
        recp.write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")
    sys.path.insert(0, str(Path(a.root).resolve()))
    try:
        import numpy as np
        import torch

        rec["torch"], rec["hip"] = torch.__version__, getattr(torch.version, "hip", None)
        rec["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
        from core.inference.diffusion import DiffusionBackend
        eng = DiffusionBackend()
        t0 = time.perf_counter()
        eng.begin_load(a.model)
        while True:
            p = eng.load_progress() or {}
            if p.get("phase") == "ready":
                break
            if p.get("phase") == "error" or p.get("error"):
                raise RuntimeError(f"load failed: {p.get('error')}")
            if time.perf_counter() - t0 > 7200:
                raise TimeoutError(str(p))
            time.sleep(0.25)
        rec["load_s"] = round(time.perf_counter() - t0, 2)
        st = eng.status() or {}
        rec["status_load"] = {k: st.get(k) for k in ("speed_mode", "speed_optims", "transformer_quant", "device", "dtype")}
        pipe = eng._state.pipe
        vae = pipe.vae
        rec["pipeline_class"] = type(pipe).__name__
        rec["vae_class"] = type(vae).__name__
        rec["vae_dtype"] = str(next(vae.parameters()).dtype)
        rec["vae_tiling"] = bool(getattr(vae, "use_tiling", False))
        rec["vae_decode_is_patched"] = "decode" in vae.__dict__
        vdec = vae.decode
        cap: dict = {}
        calls: list = []

        def decode(*x, **k):
            if x and hasattr(x[0], "shape"):
                cap["z"] = x[0].detach().clone()
                cap["k"] = dict(k)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            r = vdec(*x, **k)
            torch.cuda.synchronize()
            calls.append(round(time.perf_counter() - t1, 4))
            return r
        vae.decode = decode
        save()
        latents = {}
        for res in [int(x) for x in a.res.split(",") if x]:
            for r in range(2):
                calls.clear()
                cap.clear()
                torch.cuda.synchronize()
                t = time.perf_counter()
                try:
                    out_r = eng.generate(prompt = PROMPT, seed = SEED, width = res, height = res, steps = a.steps,
                                         guidance = 1.0)
                except Exception as exc:  # noqa: BLE001
                    rec["renders"].append({"res": res, "r": r, "error": repr(exc)[:800]})
                    save()
                    break
                torch.cuda.synchronize()
                img = out_r["images"][0].convert("RGB")
                arr = np.asarray(img, dtype = np.uint8)
                rec["renders"].append({"res": res, "r": r, "wall_s": round(time.perf_counter() - t, 3),
                                       "decode_calls_s": list(calls), "md5": hashlib.md5(arr.tobytes()).hexdigest(),
                                       "z_shape": list(cap["z"].shape) if "z" in cap else None,
                                       "z_dtype": str(cap["z"].dtype) if "z" in cap else None})
                if r == 1 and "z" in cap:
                    latents[res] = (cap["z"], cap["k"])
                    img.save(out / f"{a.tag}_studio_{res}.png")
                save()
        if "decode" in vae.__dict__:
            del vae.__dict__["decode"]
        if vae.decode != vdec:
            vae.decode = vdec
        if not latents:
            raise RuntimeError("no latent captured: Studio never called pipe.vae.decode")

        sys.path.insert(0, a.ck)
        import comfy_kitchen
        from comfy_kitchen.registry import registry
        rec["comfy_kitchen"] = {"version": getattr(comfy_kitchen, "__version__", None), "file": comfy_kitchen.__file__,
                                "hip_available": registry.is_available("hip"),
                                "backends": {k: str(v)[:300] for k, v in (registry.list_backends() or {}).items()}}
        sys.path.insert(0, str(HERE))
        import tn_build
        dev = torch.device("cuda", 0)
        dec, info = tn_build.build(vae, torch.float16, dev)
        rec["thenoise"] = info
        save()
        ref = type(vae).from_config(vae.config)
        ref.load_state_dict({k: v.float() for k, v in vae.state_dict().items()})
        ref = ref.to(device = dev, dtype = torch.float32).eval()

        def sample(y):
            y = y[0] if isinstance(y, (tuple, list)) else getattr(y, "sample", y)
            return y.float().clamp(-1, 1)

        def psnr(x, y):
            mse = float(((x - y) ** 2).mean())
            return round(10 * math.log10(4.0 / max(mse, 1e-20)), 3)

        def u8(y):
            return ((y[0].permute(1, 2, 0) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu().numpy()

        def psnr8(x, y):
            mse = float(((x.astype("float64") - y.astype("float64")) ** 2).mean())
            return round(10 * math.log10(255.0 ** 2 / max(mse, 1e-20)), 3)

        def timed(fn):
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            t1 = time.perf_counter()
            y = fn()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t1
            return y, dt, (torch.cuda.max_memory_allocated() - base) / 2 ** 30

        def kernels(fn):
            from torch.profiler import ProfilerActivity, profile
            with profile(activities = [ProfilerActivity.CUDA]) as prof:
                fn()
                torch.cuda.synchronize()
            ev = [e for e in prof.key_averages() if (getattr(e, "self_device_time_total", 0) or 0) > 0]
            tot = sum(e.self_device_time_total for e in ev) or 1
            ev.sort(key = lambda e: -e.self_device_time_total)
            return {"total_device_ms": round(tot / 1e3, 2),
                    "top": [[e.key[:100], e.count, round(e.self_device_time_total / 1e3, 2),
                             round(100 * e.self_device_time_total / tot, 1)] for e in ev[:14]]}

        for res, (z, k) in latents.items():
            row: dict = {"z_shape": list(z.shape)}
            rec["res"][str(res)] = row
            fa = lambda: vdec(z, **k)  # noqa: E731
            zb = z.to(torch.float16)
            fb = lambda: dec(zb)  # noqa: E731
            with torch.inference_mode():
                ya, ta0, _ = timed(fa)
                c0 = dict(tn_build.COUNTS)
                yb, tb0, _ = timed(fb)
                row["engagement_one_decode"] = {kk: tn_build.COUNTS[kk] - c0.get(kk, 0) for kk in tn_build.COUNTS
                                                if tn_build.COUNTS[kk] - c0.get(kk, 0)}
                row["first_s"] = {"A": round(ta0, 4), "B": round(tb0, 4)}
                yr = sample(ref.decode(z.float(), **k))
                sa, sb = sample(ya), sample(yb)
                ia, ib, ir = u8(sa), u8(sb), u8(yr)
                row["psnr_B_vs_A"] = psnr(sb, sa)
                row["psnr_A_vs_fp32"] = psnr(sa, yr)
                row["psnr_B_vs_fp32"] = psnr(sb, yr)
                row["psnr8_B_vs_A"] = psnr8(ib, ia)
                row["max_abs_B_vs_A"] = round(float((sb - sa).abs().max()), 5)
                row["md5"] = {"A": hashlib.md5(ia.tobytes()).hexdigest(), "B": hashlib.md5(ib.tobytes()).hexdigest()}
                from PIL import Image
                Image.fromarray(ib).save(out / f"{a.tag}_thenoise_{res}.png")
                del ya, yb, yr, sa, sb
                for _ in range(2):
                    timed(fa)
                    timed(fb)
                ts = {"A": [], "B": []}
                pk = {"A": [], "B": []}
                for i in range(a.rounds):
                    order = (("A", fa), ("B", fb)) if i % 2 == 0 else (("B", fb), ("A", fa))
                    for name, fn in order:
                        y, dt, peak = timed(fn)
                        del y
                        ts[name].append(round(dt * 1e3, 2))
                        pk[name].append(round(peak, 3))
                for name in ("A", "B"):
                    m = statistics.median(ts[name])
                    row[name] = {"ms": ts[name], "median_ms": round(m, 2),
                                 "spread": round((max(ts[name]) - min(ts[name])) / m, 4), "peak_gib": max(pk[name])}
                row["speedup_A_over_B"] = round(row["A"]["median_ms"] / row["B"]["median_ms"], 3)
                save()
                try:
                    row["kernels"] = {"A": kernels(fa), "B": kernels(fb)}
                except Exception as exc:  # noqa: BLE001
                    row["kernels_error"] = repr(exc)[:400]
            save()
            torch.cuda.empty_cache()
        rec["counts_end"] = dict(tn_build.COUNTS)
        rec["verdict"] = "ok"
    except BaseException as exc:  # noqa: BLE001
        rec["verdict"] = "error"
        rec["error"] = repr(exc)[:2000]
        rec["traceback"] = traceback.format_exc()[-5000:]
        print(rec["traceback"], flush = True)
    save()
    print("ARM_DONE", a.tag, rec["verdict"], flush = True)
    os._exit(0 if rec["verdict"] == "ok" else 3)


if __name__ == "__main__":
    main()
