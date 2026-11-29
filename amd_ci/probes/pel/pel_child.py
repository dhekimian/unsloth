#!/usr/bin/env python3
"""One arm of the ROCm patch-embed probe, in its own process (a sticky HIP error poisons the process).

  embed  : the state's tree installs Studio's patch-embed rewrite on a stand-in pipe holding transformers'
           Qwen3VLVisionPatchEmbed (Qwen3-VL-4B vision dims: 1024 ch, patch 16, temporal 2), then runs N patches
           through the real forward. --dtype bf16 | fp32 | h3 (fp32 pixels on bf16 weights inside H3's float32 mode).
  ref    : the same weights / pixels through the stock Conv3d (run it under MIOPEN_FIND_MODE=FAST).
  encode : the whole Qwen3VLVisionModel (4B dims, random weights) on a 1 x 128 x 128 grid (16384 patches), bf16,
           after the state's tree installs the rewrite.
Writes JSON to --out after every step, the output tensor to --tensor."""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
import types


def save(path, obj):
    with open(path, "w", encoding = "utf-8") as fh:
        json.dump(obj, fh, indent = 1, default = str)


def vision_config():
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    return Qwen3VLVisionConfig(depth = 24, hidden_size = 1024, intermediate_size = 4096, num_heads = 16,
                               out_hidden_size = 2560, patch_size = 16, temporal_patch_size = 2,
                               spatial_merge_size = 2, num_position_embeddings = 2304,
                               deepstack_visual_indexes = [5, 11, 17])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices = ("embed", "ref", "encode"))
    ap.add_argument("--backend", required = True)
    ap.add_argument("--n", type = int, default = 16384)
    ap.add_argument("--dtype", default = "bf16", choices = ("bf16", "fp32", "h3"))
    ap.add_argument("--out", required = True)
    ap.add_argument("--tensor", default = "")
    ap.add_argument("--device", default = "cuda")  # cpu: harness self-test only
    a = ap.parse_args()
    out: dict = {"mode": a.mode, "dtype": a.dtype, "n": a.n, "verdict": "running", "steps": []}
    save(a.out, out)
    try:
        sys.path.insert(0, a.backend)
        import torch
        dev = a.device
        if dev == "cuda":
            arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
        else:
            torch.cuda.synchronize = lambda *x: None
            arch = "cpu"
            torch.version.hip = "selftest"
        out.update(torch = torch.__version__, hip = torch.version.hip, arch = arch, platform = sys.platform)
        from core.inference import diffusion_patch_embed as pe
        out["module_file"] = pe.__file__
        out["has_rocm_build"] = hasattr(pe, "_rocm_build")
        if dev == "cpu":
            pe._is_cuda = lambda _x: True
        calls = []
        real = pe.patch_conv_as_linear
        pe.patch_conv_as_linear = lambda *x: calls.append(1) or real(*x)
        target = types.SimpleNamespace(device = "cuda", torch_device = "cuda:0", backend = "rocm")
        cfg = vision_config()
        torch.manual_seed(0)
        if a.mode == "encode":
            from transformers.models.qwen3_vl import modeling_qwen3_vl as M
            with torch.device(dev):
                model = M.Qwen3VLVisionModel._from_config(cfg, torch_dtype = torch.bfloat16).eval()
            holder = torch.nn.Module()
            holder.visual = model
            out["installed"] = pe.install_patch_embed_linear(types.SimpleNamespace(components = {"te": holder}), target)
            px = torch.randn(16384, 1536, generator = torch.Generator().manual_seed(1)).to(dev, torch.bfloat16)
            grid = torch.tensor([[1, 128, 128]], device = dev)
            with torch.inference_mode():
                for i in range(2):
                    rec = {"i": i, "started": True}
                    out["steps"].append(rec)
                    save(a.out, out)
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    y = model(px, grid_thw = grid)
                    y = getattr(y, "pooler_output", None) if not isinstance(y, (tuple, torch.Tensor)) else y
                    y = y[0] if isinstance(y, tuple) else y
                    torch.cuda.synchronize()
                    rec.update(wall_ms = round((time.perf_counter() - t) * 1e3, 1), shape = list(y.shape),
                               finite = bool(torch.isfinite(y.float()).all()))
            out["linear_calls"] = len(calls)
            out["verdict"] = "ok"
            save(a.out, out)
            return 0
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed
        wdt = torch.float32 if a.dtype == "fp32" else torch.bfloat16
        xdt = torch.bfloat16 if a.dtype == "bf16" else torch.float32
        embed = Qwen3VLVisionPatchEmbed(cfg)  # fp32 init on the CPU, seeded: identical in every arm
        embed = embed.to(dev, wdt).eval()
        holder = torch.nn.Module()
        holder.patch_embed = embed
        if a.mode == "embed":
            out["installed"] = pe.install_patch_embed_linear(types.SimpleNamespace(components = {"te": holder}), target)
        x = torch.randn(a.n, 1536, generator = torch.Generator().manual_seed(1)).to(dev, xdt)
        ctx = None
        if a.dtype == "h3":
            from core.inference.h3_vision_fp32 import _float32_mode_class
            ctx = _float32_mode_class()
        res = None
        with torch.inference_mode():
            for i in range(3):
                rec = {"i": i, "started": True}
                out["steps"].append(rec)
                save(a.out, out)
                torch.cuda.synchronize()
                t = time.perf_counter()
                if ctx is not None:
                    with ctx([x]):
                        y = embed(x) if a.mode == "embed" else torch.nn.Conv3d.forward(
                            embed.proj, x.view(-1, 3, 2, 16, 16)).view(-1, 1024)
                else:
                    y = embed(x) if a.mode == "embed" else torch.nn.Conv3d.forward(
                        embed.proj, x.view(-1, 3, 2, 16, 16).to(wdt)).view(-1, 1024)
                torch.cuda.synchronize()
                rec.update(wall_ms = round((time.perf_counter() - t) * 1e3, 3), shape = list(y.shape),
                           dtype = str(y.dtype), finite = bool(torch.isfinite(y.float()).all()))
                res = y
        out["linear_calls"] = len(calls)
        # fp64 CPU oracle on the first 256 rows
        k = 256
        w = embed.proj.weight.double().cpu().reshape(1024, -1)
        b = embed.proj.bias.double().cpu()
        xin = x[:k].double().cpu() if a.dtype != "bf16" else x[:k].double().cpu()
        ref64 = torch.nn.functional.linear(xin, w, b)
        out["maxabs_vs_fp64"] = float((res[:k].double().cpu() - ref64).abs().max())
        out["oracle_absmax"] = float(ref64.abs().max())
        if a.tensor:
            torch.save(res.cpu(), a.tensor)
        out["verdict"] = "ok"
    except Exception:  # noqa: BLE001 - recorded; a native crash ends the process instead
        out["verdict"] = "error"
        out["error"] = traceback.format_exc()[-2500:]
    save(a.out, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
