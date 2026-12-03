#!/usr/bin/env python3
"""Probe: real-device tiled decodes through Studio's VAE canvas (speed levers on, as H3-Image installs it), each
mode in a fresh child: tile graph captures, replays, the race decision and canvas bytes vs eager."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

_CHILD = r'''
import json, os, sys
sys.path.insert(0, sys.argv[1])
out = {"platform": sys.platform}
try:
    import torch
    out["torch"] = torch.__version__
    out["hip"] = getattr(torch.version, "hip", None)
    out["cuda_available"] = torch.cuda.is_available()
    out["device"] = torch.cuda.get_device_name(0) if out["cuda_available"] else None
    from core.inference import diffusion_vae_canvas as C
    from core.inference.diffusion_minimax_h3_image import vae_class
    captures = {"n": 0}
    real_init = C.TileGraphs.__init__
    def counted(self, *a, **k):
        captures["n"] += 1
        return real_init(self, *a, **k)
    C.TileGraphs.__init__ = counted
    torch.manual_seed(0)
    vae = vae_class()(latent_channels=8, block_out_channels=(16, 32), layers_per_block=1,
        spatial_downsample_factors=(2, 2), temporal_downsample_factors=(1, 1), norm_num_groups=8,
        decoder_num_layers=2, decoder_num_attention_heads=2, decoder_attention_head_dim=16,
        decoder_num_register_tokens=2, decoder_ffn_mult=2, latents_mean=(0.0,) * 8, latents_std=(1.0,) * 8).eval()
    vae.tile_sample_min_height = vae.tile_sample_min_width = 16
    vae.tile_sample_min_overlap_height = vae.tile_sample_min_overlap_width = 4
    vae.to("cuda")
    out["levers"] = list(C.install(vae, "cuda", speed=True))
    out["arms"] = list(C._graph_arms(vae, torch.device("cuda")))
    z = torch.randn(1, 8, 24, 24, generator=torch.Generator().manual_seed(4)).cuda()
    with torch.no_grad():
        ref = C.canvas_decode(vae, z, decode=lambda t: vae.decoder(vae.post_quant_conv(t))).clone()
        torch.cuda.synchronize()
        equal, replays = [], 0
        for _ in range(int(sys.argv[2])):
            got = vae.decode(z, return_dict=False)[0]
            torch.cuda.synchronize()
            equal.append(bool(torch.equal(got, ref)))
            st = vae._unsloth_canvas_stats
            replays += int(st.get("graph_replays", 0))
        out["stats"] = {k: (v if isinstance(v, (int, float, str, bool, type(None), dict)) else str(v))
                        for k, v in st.items()}
    out["decodes"] = len(equal)
    out["all_equal_eager"] = all(equal)
    out["captures"] = captures["n"]
    out["replays"] = replays
    out["decided"] = st.get("graph_decided")
except Exception as exc:
    import traceback
    out["error"] = repr(exc)
    out["traceback"] = traceback.format_exc()[-3000:]
print("PROBE_JSON " + json.dumps(out, default=str))
'''


_PIP = {"PIL": "pillow", "yaml": "pyyaml", "cv2": "opencv-python-headless", "sklearn": "scikit-learn"}


def _ensure_diffusers(py: str) -> str:
    r = subprocess.run([py, "-c", "import diffusers"], capture_output=True)
    if r.returncode == 0:
        return "present"
    r = subprocess.run([py, "-m", "pip", "install", "-q", "diffusers>=0.35", "transformers", "safetensors"],
                       capture_output=True, text=True)
    return f"installed rc={r.returncode} {r.stderr[-400:]}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--decodes", type=int, default=10)
    a = ap.parse_args()
    backend = str(Path(a.checkout) / "studio" / "backend")
    obs = {"state": a.state, "diffusers": _ensure_diffusers(sys.executable), "modes": {}}
    for mode, env_val in (("default", None), ("off", "0")):
        env = dict(os.environ)
        env.pop("UNSLOTH_DIFFUSION_VAE_TILE_GRAPHS", None)
        if env_val is not None:
            env["UNSLOTH_DIFFUSION_VAE_TILE_GRAPHS"] = env_val
        env["PYTHONPATH"] = backend
        for _ in range(12):
            r = subprocess.run([sys.executable, "-c", _CHILD, backend, str(a.decodes)], env=env,
                               capture_output=True, text=True, timeout=1800, cwd=backend)
            line = next((l for l in r.stdout.splitlines() if l.startswith("PROBE_JSON ")), None)
            res = json.loads(line[len("PROBE_JSON "):]) if line else {"error": f"no probe line, rc={r.returncode}"}
            m = re.match(r"ModuleNotFoundError\(\"No module named '([^'.]+)", res.get("error") or "")
            if not m:
                break
            pkg = _PIP.get(m.group(1), m.group(1))
            pi = subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], capture_output=True, text=True)
            obs.setdefault("installed", []).append(f"{pkg} rc={pi.returncode}")
            if pi.returncode:
                break
        res["rc"] = r.returncode
        if r.returncode or not line:
            res["stderr_tail"] = (r.stderr or "")[-3000:]
        obs["modes"][mode] = res
    Path(a.out).write_text(json.dumps(obs, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
