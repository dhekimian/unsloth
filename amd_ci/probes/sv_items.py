#!/usr/bin/env python3
"""gfx1151 items for carbon2#1 step 0 (thenoise strip-fused FLUX.2 VAE decode vs Studio's decode; observe only).

  smoke   comfy-kitchen 0.2.42 (PyPI wheel, prebuilt HIP extension) installed with --no-deps into a private --target
          dir (Studio's venv untouched); in the Studio venv: HIP backend available, thenoise fused_available(fp16),
          and the vendored decoder fused vs its own plain path on random weights at a 64x64 latent (PSNR, counters).
  decode  probes/sv/decode_arm.py: Studio klein 4B load at defaults, real latents at 1024^2 and 2048^2, A (Studio)
          vs B (thenoise) vs fp32 reference. No token is read or passed (public unsloth/* repo, token=False).
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from sv_common import R9, child_env, prefetch, run_code, run_py

KLEIN = "unsloth/FLUX.2-klein-4B"
CK_SPEC = "comfy-kitchen==0.2.42"

SMOKE = r'''
import json, math, sys
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import torch
out = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
       "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)}
import comfy_kitchen
from comfy_kitchen.registry import registry
out["ck_file"] = comfy_kitchen.__file__
out["hip_available"] = registry.is_available("hip")
out["backends"] = {k: str(v)[:300] for k, v in (registry.list_backends() or {}).items()}
import tn_build
from diffusers import AutoencoderKLFlux2
torch.manual_seed(0)
vae = AutoencoderKLFlux2().eval()
with torch.no_grad():
    for p in vae.parameters():
        p.add_(torch.randn_like(p) * 0.01)
dev = torch.device("cuda", 0)
dec_f, info = tn_build.build(vae, torch.float16, dev, fused_flag = True)
dec_p, _ = tn_build.build(vae, torch.float16, dev, fused_flag = False)
out["info"] = info
z = torch.randn(1, 32, 64, 64, device = dev, dtype = torch.float16)
with torch.inference_mode():
    c0 = dict(tn_build.COUNTS)
    yf = dec_f(z).float().clamp(-1, 1)
    out["counts"] = {k: tn_build.COUNTS[k] - c0.get(k, 0) for k in tn_build.COUNTS if tn_build.COUNTS[k] - c0.get(k, 0)}
    yp = dec_p(z).float().clamp(-1, 1)
    mse = float(((yf - yp) ** 2).mean())
    out["psnr_fused_vs_plain"] = round(10 * math.log10(4.0 / max(mse, 1e-20)), 3)
    out["finite"] = bool(torch.isfinite(yf).all())
print("R9JSON " + json.dumps(out), flush = True)
'''


def item_smoke(ctx, obs):
    tgt = Path(ctx["scratch"]) / "ck_target"
    r = subprocess.run([ctx["py"], "-m", "pip", "install", "--no-deps", "--target", str(tgt), CK_SPEC],
                       capture_output = True, text = True, env = child_env(ctx, None, "ckpip"), timeout = 1800)
    if r.returncode != 0:
        # Studio venvs are uv-built and may lack pip.
        r = subprocess.run(["uv", "pip", "install", "--python", ctx["py"], "--no-deps", "--target", str(tgt), CK_SPEC],
                           capture_output = True, text = True, env = child_env(ctx, None, "ckuv"), timeout = 1800)
    obs["ck_install"] = {"rc": r.returncode, "tail": (r.stdout + r.stderr)[-1500:], "target": str(tgt)}
    ctx["ck"] = str(tgt)
    ctx["save"]()
    if r.returncode != 0:
        raise RuntimeError("comfy-kitchen install failed")
    obs["smoke"] = run_code(ctx, SMOKE, [str(tgt), str(R9)], timeout = 1800, tag = "smoke")
    ctx["save"]()
    s = obs["smoke"]
    if not s.get("hip_available") or not (s.get("info") or {}).get("fused_available"):
        raise RuntimeError(f"smoke failed: {json.dumps(s)[:800]}")


def item_decode(ctx, obs):
    res: dict = {}
    obs["decode"] = res
    res["prefetch"] = prefetch(ctx, KLEIN)
    ctx["save"]()
    od = Path(ctx["work"]) / "decode"
    od.mkdir(parents = True, exist_ok = True)
    tag = "decode_main"
    rec = run_py(ctx, R9 / "decode_arm.py", ["--root", ctx["main_backend"], "--model", KLEIN, "--tag", tag,
                                             "--out", od, "--ck", ctx.get("ck") or str(Path(ctx["scratch"]) / "ck_target"),
                                             "--rounds", "7"], None, timeout = 5400, tag = tag)
    rp = od / f"{tag}.json"
    if rp.is_file():
        rec.update(json.loads(rp.read_text(encoding = "utf-8")))
    else:
        rec["verdict"] = rec.get("verdict") or "missing"
    res["arm"] = rec
    ctx["save"]()


ITEMS = {"smoke": item_smoke, "decode": item_decode}
