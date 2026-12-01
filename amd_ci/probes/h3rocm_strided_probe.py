#!/usr/bin/env python3
"""Probe: MiniMax-H3-Image strided attention processor on ROCm (observes only; judged by criteria/h3rocm_strided.py).

The DiT is the real MiniMaxAI/MiniMax-H3-Image transformer_diffusers config (full width: 56 heads x 128, hidden 5376,
ffn 14336) with ``--layers`` of its 50 blocks, synthetic bf16 weights (seeded, no download, no token), built through
Studio's own ``transformer_class()``. Studio's ``install_h3_image_speed`` is applied exactly as a resident load does
(plan placement "resident"); its levers are recorded. Then, on the same model and inputs, arms are interleaved per round:

  M     the processors + backend main's install left (what a gfx1151 user runs today)
  M2    M again (A/A arm)
  F0    stock processor class, SDPA kernel pinned to _native_flash (separates the kernel pin from the processor)
  F1    strided processor (install_strided_attention, qk_rope requested), _native_flash
  E0/E1 the same pair on _native_efficient
  P     head state only: a fresh install with UNSLOTH_H3_IMAGE_ROCM_STRIDED=_native_flash (the patched production path)

Per arm: forward seconds (synchronised) per call, output PSNR / max abs vs M (same inputs). One forward = one
denoise step of one CFG branch at ``--layers`` blocks."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
import traceback
import types
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")  # Studio sets this process-wide (main.py)
for _k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
    os.environ.pop(_k, None)

CONFIG = {
    "num_attention_heads": 56, "attention_head_dim": 128, "hidden_size": 5376, "num_layers": 50,
    "num_refiner_layers": 2, "ffn_dim": 14336, "in_channels": 24, "patch_size": [1, 2, 2], "text_dim": 5120,
    "freq_dim": 256, "time_embed_hidden_dim": 5376, "time_embed_dim": 2688, "rope_freq_dim": 16,
    "rope_theta": 10000.0, "norm_eps": 1e-05, "qk_norm_eps": 1e-05, "final_norm_eps": 1e-05, "num_pdd_heads": 6,
}
TINY = dict(CONFIG, num_attention_heads = 2, attention_head_dim = 128, hidden_size = 256, ffn_dim = 512, text_dim = 64,
            time_embed_hidden_dim = 256, time_embed_dim = 128)


def _write(path: Path, obs: dict) -> None:
    path.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")


def psnr(ref, x) -> dict:
    import torch
    ref = ref.float()
    x = x.float()
    mse = float(torch.mean((ref - x) ** 2))
    rng = float(ref.max() - ref.min())
    return {"psnr_db": (float("inf") if mse == 0 else 10 * math.log10(rng * rng / mse)), "mse": mse,
            "max_abs": float((ref - x).abs().max()), "range": rng, "finite": bool(torch.isfinite(x).all())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--layers", type = int, default = 8)
    ap.add_argument("--sizes", default = "1024,2048")
    ap.add_argument("--text", type = int, default = 256)
    ap.add_argument("--rounds", type = int, default = 5)
    ap.add_argument("--calls", type = int, default = 3)
    ap.add_argument("--tiny", action = "store_true")
    ap.add_argument("--device", default = "cuda")
    a = ap.parse_args()
    obs: dict = {"state": a.state, "layers": a.layers, "rounds": a.rounds, "calls": a.calls, "arms": {}}
    try:
        run(a, obs)
    except Exception:  # noqa: BLE001
        obs["error"] = traceback.format_exc()[-4000:]
    _write(a.out, obs)
    return 0


def run(a, obs: dict) -> None:
    sys.path.insert(0, str(a.checkout / "studio" / "backend"))
    import torch

    from core.inference import diffusion_minimax_h3_image as h3i
    from core.inference import diffusion_minimax_h3_image_speed as S
    from core.inference import video_minimax_h3_attn as A
    from core.inference import video_minimax_h3_qknorm as Q

    obs["module_file"] = S.__file__
    obs["patched"] = "UNSLOTH_H3_IMAGE_ROCM_STRIDED" in Path(S.__file__).read_text(encoding = "utf-8")
    dev = torch.device(a.device)
    obs["torch"] = torch.__version__
    obs["hip"] = getattr(torch.version, "hip", None)
    if dev.type == "cuda":
        props = torch.cuda.get_device_properties(dev)
        obs["arch"] = str(getattr(props, "gcnArchName", "")).split(":")[0]
        obs["device_name"] = props.name
        obs["mem_get_info"] = list(torch.cuda.mem_get_info(dev))
    try:
        import diffusers
        obs["diffusers"] = diffusers.__version__
    except Exception as exc:  # noqa: BLE001
        obs["diffusers"] = repr(exc)
    obs["classes_source"] = h3i.classes_source()

    cfg = dict(TINY if a.tiny else CONFIG)
    cfg["num_layers"] = a.layers
    t0 = time.time()
    cls = h3i.transformer_class()
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(dev):
            model = cls(**cfg).eval()
    finally:
        torch.set_default_dtype(prev)
    g = torch.Generator(device = dev).manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.fill_(1.0)
            else:
                p.copy_((torch.randn(p.shape, generator = g, device = dev, dtype = torch.float32) * 0.02).to(p.dtype))
    obs["build_s"] = round(time.time() - t0, 1)
    obs["params_b"] = sum(p.numel() for p in model.parameters()) / 1e9

    plan = types.SimpleNamespace(placement = "resident")
    pipe = types.SimpleNamespace(transformer = model)
    os.environ.pop("UNSLOTH_H3_IMAGE_ROCM_STRIDED", None)
    levers = S.install_h3_image_speed(pipe, plan, dev)
    obs["main_levers"] = list(levers)
    mods = A._h3_attention_modules(model)
    obs["attn_modules"] = len(mods)
    procs_m = [m.processor for m in mods]
    obs["main_processor"] = sorted({type(p).__name__ for p in procs_m})
    obs["main_backend"] = sorted({str(A._backend_value(getattr(p, "_attention_backend", None))) for p in procs_m})
    obs["strided_count_after_main"] = A.strided_attention_count(model)
    stock_cls = A.h3_processor_base(mods[0])
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry as REG
    active_main = REG._active_backend
    obs["registry_active_after_main"] = str(active_main)

    def arm_set(kernel: str, strided: bool) -> list:
        for m in mods:
            m.set_processor(stock_cls())
        model.set_attention_backend(kernel)
        if strided:
            n = A.install_strided_attention(model, qk_rope = None)
            assert n == len(mods), n
        return [m.processor for m in mods]

    sets = {"M": procs_m, "M2": procs_m}
    actives = {"M": active_main, "M2": active_main}
    errs = {}
    for name, kernel, strided in (("F0", "_native_flash", False), ("F1", "_native_flash", True),
                                  ("E0", "_native_efficient", False), ("E1", "_native_efficient", True)):
        try:
            sets[name] = arm_set(kernel, strided)
            actives[name] = REG._active_backend
        except Exception as exc:  # noqa: BLE001
            errs[name] = repr(exc)[:500]
    f1 = sets.get("F1") or []
    obs["F1_qk_rope_flag"] = sorted({bool(getattr(p, "_unsloth_qk_rope", False)) for p in f1})
    obs["arm_set_errors"] = errs

    def set_arm(name: str) -> None:
        for m, p in zip(mods, sets[name]):
            m.set_processor(p)
        REG.set_active_backend(actives[name])

    for size in [int(s) for s in a.sizes.split(",") if s]:
        lh = lw = size // 16
        patch = tuple(model.config.patch_size)
        tags = torch.full((a.text,), h3i.H3_IMAGE_TEXT_TAG, dtype = torch.long)
        pos, tags, image_idx, text_idx, _n = h3i.build_packed_layout(tags, [], lh, lw, patch)
        seq = int(image_idx.numel() + text_idx.numel())
        unique, index = h3i.row_timestep_plan(torch.tensor([0.75]), seq, image_idx[:0])[0]
        gi = torch.Generator().manual_seed(1)
        noise = torch.randn((1, 24, 1, lh, lw), generator = gi)
        text_dim = int(model.context_embedder.in_features)
        inputs = dict(
            hidden_states = h3i.patchify(noise, patch)[None].to(dev, torch.bfloat16),
            encoder_hidden_states = torch.randn(1, a.text, text_dim, generator = gi).to(dev, torch.bfloat16),
            timestep = unique.to(dev), timestep_indices = index.to(dev), token_tags = tags.to(dev),
            position_ids = pos.to(dev), image_indices = image_idx.to(dev), text_indices = text_idx.to(dev),
            pdd_step_index = 0, return_dict = False,
        )

        def fwd():
            with torch.no_grad():
                out = model(**inputs)[0]
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            return out

        res = {"seq": seq, "times": {}, "errors": {}, "quality": {}}
        arms = [n for n in ("M", "F0", "F1", "M2", "E0", "E1") if n in sets]
        outs = {}
        for n in list(arms):
            set_arm(n)
            try:
                outs[n] = fwd().float().cpu()
                fwd()  # warm
            except Exception as exc:  # noqa: BLE001
                res["errors"][n] = repr(exc)[:500]
                arms.remove(n)
        for r in range(a.rounds):
            order = arms[r % len(arms):] + arms[: r % len(arms)]
            for n in order:
                set_arm(n)
                for _ in range(a.calls):
                    t = time.perf_counter()
                    fwd()
                    res["times"].setdefault(n, []).append(time.perf_counter() - t)
        for n in arms:
            if n in outs and "M" in outs:
                res["quality"][n] = psnr(outs["M"], outs[n])
        res["median_s"] = {n: statistics.median(v) for n, v in res["times"].items()}
        obs["arms"][str(size)] = res

    if obs["patched"]:
        # production path with the scratch pin: a fresh install over stock processors
        for m in mods:
            m.set_processor(stock_cls())
        REG.set_active_backend(active_main)  # back to the default pick before re-installing
        os.environ["UNSLOTH_H3_IMAGE_ROCM_STRIDED"] = "_native_flash"
        try:
            obs["patched_levers"] = list(S.install_h3_image_speed(pipe, plan, dev))
            obs["patched_strided_count"] = A.strided_attention_count(model)
        except Exception as exc:  # noqa: BLE001
            obs["patched_error"] = repr(exc)[:500]
        finally:
            os.environ.pop("UNSLOTH_H3_IMAGE_ROCM_STRIDED", None)

    # the fused q/k norm + rope Triton op: does its device check pass here?
    try:
        x = torch.zeros(1, 16, 2, 128, device = dev, dtype = torch.bfloat16)
        obs["qk_rope_triton_ok"] = bool(Q._triton_ok(x))
    except Exception as exc:  # noqa: BLE001
        obs["qk_rope_triton_ok"] = repr(exc)[:300]


if __name__ == "__main__":
    sys.exit(main())
