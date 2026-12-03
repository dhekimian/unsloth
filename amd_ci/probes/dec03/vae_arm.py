#!/usr/bin/env python3
"""Item A arm (dec03, gfx1151): MiniMax-H3-Image VAE tiled decode through Studio's canvas install, one fresh process.

Loads the released image VAE (MiniMaxAI/MiniMax-H3-Image vae/, public, ~2.3 GB) with Studio's own loader, installs
the canvas exactly as the H3-Image load does (install_h3_image_vae_canvas: speed levers at their defaults), then
decodes fixed seeded latents at each size several times. Per decode: synchronized host wall ms, sha256 of the output,
the canvas stats. Per arm: HIP / CUDA graph captures (CUDAGraph.capture_begin calls) and replays.

  python vae_arm.py --root STUDIO_BACKEND --vae-root DIR --tag T --out DIR [--sizes 1024,2048] [--decodes 8]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required = True)
    ap.add_argument("--vae-root", required = True)
    ap.add_argument("--tag", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--sizes", default = "1024,2048")
    ap.add_argument("--decodes", type = int, default = 8)
    ap.add_argument("--device", default = "cuda")
    a = ap.parse_args()
    out = Path(a.out) / a.tag
    out.mkdir(parents = True, exist_ok = True)
    rec: dict = {"tag": a.tag, "verdict": "running", "platform": sys.platform, "sizes": {}}
    recp = out / "record.json"

    def save():
        recp.write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")

    sys.path.insert(0, str(Path(a.root).resolve()))
    try:
        import logging

        import torch

        logging.basicConfig(level = logging.INFO, stream = sys.stdout, format = "LOG %(name)s %(message)s")
        log = logging.getLogger("vae_arm")
        import core.inference  # noqa: F401
        from core.inference import diffusion_minimax_h3_image as H
        from core.inference import diffusion_vae_canvas as C

        rec["torch"] = torch.__version__
        rec["hip"] = getattr(torch.version, "hip", None)
        dev = torch.device(a.device)
        if dev.type == "cuda":
            rec["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
        rec["has_windows_rocm_guard"] = hasattr(C, "_windows_rocm")
        captures = {"begin": 0, "graph_ctx": 0}
        G = torch.cuda.CUDAGraph
        cb = G.capture_begin

        def capture_begin(self, *x, **k):
            captures["begin"] += 1
            return cb(self, *x, **k)

        G.capture_begin = capture_begin
        rp = G.replay
        replays = {"n": 0}

        def replay(self, *x, **k):
            replays["n"] += 1
            return rp(self, *x, **k)

        G.replay = replay
        t0 = time.perf_counter()
        vae = H.load_h3_image_vae(Path(a.vae_root))
        vae.to(dev)
        rec["load_s"] = round(time.perf_counter() - t0, 2)
        rec["levers"] = list(H.install_h3_image_vae_canvas(vae, dev, log))
        rec["canvas_graphs_flag"] = bool(vae.__dict__.get("_unsloth_canvas_graphs"))
        rec["graph_arms"] = list(C._graph_arms(vae, dev))
        ratio = int(vae.spatial_compression_ratio)
        lmean = torch.tensor(vae.config.latents_mean, device = dev).view(1, -1, 1, 1)
        lstd = torch.tensor(vae.config.latents_std, device = dev).view(1, -1, 1, 1)
        save()
        for size in [int(s) for s in a.sizes.split(",") if s]:
            g = torch.Generator(device = "cpu").manual_seed(20261203 + size)
            lat = torch.randn(1, int(vae.config.latent_channels), size // ratio, size // ratio, generator = g)
            z = (lat.to(dev) * lstd + lmean).to(H._decoder_input_dtype(vae))
            rows = []
            for i in range(a.decodes):
                c0, r0 = captures["begin"], replays["n"]
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t = time.perf_counter()
                with torch.no_grad():
                    img = vae.decode(z, return_dict = False)[0]
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                ms = (time.perf_counter() - t) * 1000.0
                arr = img.detach().float().cpu().contiguous()
                stats = dict(vae.__dict__.get("_unsloth_canvas_stats") or {})
                rows.append({"i": i, "ms": round(ms, 2), "sha": hashlib.sha256(arr.numpy().tobytes()).hexdigest(),
                             "captures": captures["begin"] - c0, "replays": replays["n"] - r0,
                             "finite": bool(torch.isfinite(arr).all()), "stats": stats})
                if i == a.decodes - 1:
                    import numpy as np
                    np.save(out / f"img_{size}.npy", arr.numpy().astype(np.float16))
                print("DECODE", size, json.dumps(rows[-1], default = str), flush = True)
            rec["sizes"][str(size)] = rows
            save()
        rec["captures_total"] = captures["begin"]
        rec["replays_total"] = replays["n"]
        if dev.type == "cuda":
            rec["reserved_gib"] = round(torch.cuda.memory_reserved() / 2**30, 3)
        rec["verdict"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["verdict"] = "error"
        rec["error"] = repr(exc)[:1500]
        rec["traceback"] = traceback.format_exc()[-5000:]
        print(rec["traceback"], flush = True)
    save()
    print("ARM_DONE", a.tag, rec["verdict"], flush = True)
    os._exit(0 if rec["verdict"] == "ok" else 3)


if __name__ == "__main__":
    main()
