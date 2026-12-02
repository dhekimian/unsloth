#!/usr/bin/env python3
"""Probe (FLUX.3 fp8 merged act quant): on the real ROCm card, what the FLUX.2 / FLUX.3 block forwards compute after
Studio's FLUX install hook, per dtype route (bf16, ConvRot int8, hosted-layout fp8), eager and inductor-compiled.

Observes only: output sha256 + max |x|, merged group count, install result, torch / HIP / arch, module file."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

CHILD = r'''
import hashlib, json, sys
sys.path.insert(0, sys.argv[1])
import torch
from diffusers.models.transformers import transformer_flux2 as f2, transformer_flux3 as f3
from core.inference import diffusion_flux_convrot_fused as fz
out = {"file": fz.__file__, "torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
       "cuda_available": torch.cuda.is_available(), "has_merged_count": hasattr(fz, "merged_count"), "cases": {}}
dev = "cuda"
out["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None) if out["cuda_available"] else None
DIM, HEADS, HD, SEQ, TXT = 3072, 24, 128, 256, 64

def rope(n):
    g = torch.Generator().manual_seed(1)
    a = torch.rand(n, HD, generator=g) * 3
    return a.cos().to(dev), a.sin().to(dev)

def quant(block, route):
    if route == "bf16":
        return block
    if route == "int8_convrot":
        from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_
        from core.inference.diffusion_convrot import _install_rotation
        for m in block.modules():
            if type(m) is torch.nn.Linear and m.in_features % 256 == 0:
                _install_rotation(m, 256)
        quantize_(block, Int8DynamicActivationInt8WeightConfig(version=2), filter_fn=lambda m, n: isinstance(m, torch.nn.Linear))
        return block
    from core.inference.diffusion_comfy_quant import _fp8_tensor
    for name, m in block.named_modules():
        if type(m) is torch.nn.Linear:
            w = m.weight.detach().float()
            s = w.abs().amax(1, keepdim=True).clamp(min=1e-12) / 448.0
            t = _fp8_tensor(name + ".weight", (w / s).to(torch.float8_e4m3fn), s.squeeze(1), torch.bfloat16)
            m.weight = torch.nn.Parameter(t, requires_grad=False)
    return block

bf = torch.bfloat16
torch.manual_seed(0)
hs, enc = torch.randn(1, SEQ, DIM, device=dev, dtype=bf), torch.randn(1, TXT, DIM, device=dev, dtype=bf)
m3, c3 = torch.randn(1, 1, 3 * DIM, device=dev, dtype=bf) * 0.1, torch.randn(1, 1, 3 * DIM, device=dev, dtype=bf) * 0.1
m6i, m6t = torch.randn(1, 6 * DIM, device=dev, dtype=bf) * 0.1, torch.randn(1, 6 * DIM, device=dev, dtype=bf) * 0.1
CASES = {
    "f3_mode": ("Flux3Transformer2DModel", lambda: f3.Flux3ModeTransformerBlock(DIM, HEADS, HD), lambda b: b(hs, m3, rope(SEQ))),
    "f3_single": ("Flux3Transformer2DModel", lambda: f3.Flux3SingleTransformerBlock(DIM, HEADS, HD), lambda b: b(hs, enc, m3, c3, rope(SEQ + TXT))),
    "f2_double": ("Flux2Transformer2DModel", lambda: f2.Flux2TransformerBlock(DIM, HEADS, HD), lambda b: b(hs, enc, m6i, m6t, image_rotary_emb=rope(SEQ + TXT))),
    "f2_single": ("Flux2Transformer2DModel", lambda: f2.Flux2SingleTransformerBlock(DIM, HEADS, HD), lambda b: b(hs, enc, m6i[:, :3 * DIM], image_rotary_emb=rope(SEQ + TXT), split_hidden_states=True)),
}

def flat(o):
    return [o] if torch.is_tensor(o) else [t for x in o for t in flat(x)]

for route in ("bf16", "int8_convrot", "fp8"):
    for name, (cls_name, build, call) in CASES.items():
        for mode in ("eager", "compiled"):
            key = f"{route}:{name}:{mode}"
            try:
                fz.uninstall()
                torch.manual_seed(0)
                blk = quant(build().to(dev, bf).eval(), route)
                cls = type(cls_name, (torch.nn.Module,), {})
                den = cls(); den.blk = blk
                hashes = []
                with torch.no_grad():
                    res = fz.install(den)
                    for _rep in range(2):  # two fresh compiles: a case whose own repeats differ is not comparable
                        torch._dynamo.reset()
                        runner = torch.compile(blk, fullgraph=False) if mode == "compiled" else blk
                        o = flat(call(runner))
                        torch.cuda.synchronize()
                        hashes.append(hashlib.sha256(b"".join(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes() for t in o)).hexdigest())
                h = hashes[0]
                out["cases"][key] = {"sha256": h, "repeatable": hashes[0] == hashes[1], "absmax": max(float(t.float().abs().max()) for t in o),
                                     "finite": all(bool(torch.isfinite(t.float()).all()) for t in o),
                                     "merged": fz.merged_count(den) if hasattr(fz, "merged_count") else 0,
                                     "install": {k: str(v)[:200] for k, v in res.items()}}
            except Exception as exc:
                out["cases"][key] = {"error": f"{type(exc).__name__}: {exc}"[:500]}
            fz.uninstall()
print("PROBE_JSON " + json.dumps(out, default=str))
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    a = ap.parse_args()
    backend = str(a.checkout / "studio" / "backend")
    runs = []
    for _ in range(2):  # two processes: a case whose hash moves between processes is not comparable across states
        p = subprocess.run([sys.executable, "-c", CHILD, backend], cwd = backend, capture_output = True, text = True,
                           timeout = 3000, encoding = "utf-8", errors = "replace")
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("PROBE_JSON ")), None)
        runs.append(json.loads(line[len("PROBE_JSON "):]) if line else {"error": (p.stderr or p.stdout)[-3000:], "rc": p.returncode})
    obs = runs[0]
    second = runs[1].get("cases") or {}
    for k, v in (obs.get("cases") or {}).items():
        if "sha256" in v:
            v["repeatable"] = bool(v.get("repeatable")) and second.get(k, {}).get("sha256") == v["sha256"]
    obs["state"] = a.state
    a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
