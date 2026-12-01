#!/usr/bin/env python3
"""r15-neon0#4: share of RMSNorm + AdaLN modulate + RoPE in one eager MOSS-Image denoiser call at 1024x1024 (gfx1151).

  moss_share.py --backend <tree>/studio/backend --out J [--layers 42] [--text 256] [--hw 64] [--reps 5]

Studio's own MOSSImageTransformer (core.inference.diffusion_moss_image, eager, bf16) is built from the released
config (dim 3072, 24 heads, 42 blocks) with random weights on the GPU (op times do not depend on weight values; no
download). Input = refined text (Studio refines once per prompt), so one call = 42 _Block + final head.
1. step_ms: median of --reps synchronised forward calls (2 warm first).
2. in-graph: one more call with _RMSNorm.forward and the module's _rotate wrapped in synchronised CUDA-event timers
   (catches every call with its real inputs; the sync adds no GPU work).
3. replay: each target op at its real shape, 50 iterations between CUDA events, median, times its per-call count:
   norm1 / norm2 (RMSNorm [1,L,3072]), q_norm / k_norm (RMSNorm [1,L,24,128]), AdaLN modulate
   y * (1 + scale) + shift ([1,L,3072]), RoPE _rotate on q and k ([1,L,24,128]), final norm + modulate; plus the
   gated residual x + o * gate (reported apart, not in the share).
share = (norms + modulate + rope) / step_ms. JSON to --out only; never reads a token."""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
import traceback

CFG = dict(dim = 3072, ffn_dim = 8192, num_heads = 24, num_layers = 42, text_dim = 4096, freq_dim = 256,
           latent_channels = 128, rope_base = 10000.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--layers", type = int, default = 42)
    ap.add_argument("--text", type = int, default = 256)
    ap.add_argument("--hw", type = int, default = 64, help = "latent token grid side (64 = 1024px)")
    ap.add_argument("--reps", type = int, default = 5)
    a = ap.parse_args()
    for k in [k for k in os.environ if "TOKEN" in k]:
        os.environ.pop(k, None)
    sys.path.insert(0, os.path.abspath(a.backend))
    obs: dict = {"args": vars(a)}

    def save():
        with open(a.out, "w", encoding = "utf-8") as fh:
            fh.write(json.dumps(obs, indent = 1, default = str))
    t0 = time.time()
    try:
        import torch
        from core.inference import diffusion_moss_image as M
        obs["env"] = {"torch": torch.__version__, "hip": torch.version.hip, "platform": sys.platform,
                      "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None),
                      "module": M.__file__}
        dev = torch.device("cuda")
        cfg = dict(CFG, num_layers = a.layers)
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with dev:
                model = M.MOSSImageTransformer(**cfg)
        finally:
            torch.set_default_dtype(prev)
        model = model.to(dev, torch.bfloat16).eval()
        with torch.no_grad():
            for p in model.parameters():  # keep activations finite through 42 random blocks
                if p.dim() == 2:
                    p.mul_(0.25)
        obs["params_b"] = sum(p.numel() for p in model.parameters()) / 1e9
        hw, L_txt = a.hw, a.text
        L = hw * hw + L_txt
        g = torch.Generator(device = "cuda").manual_seed(0)
        lat = torch.randn((1, 128, hw, hw), generator = g, device = dev).to(torch.bfloat16)
        txt = torch.randn((1, L_txt, 3072), generator = g, device = dev).to(torch.bfloat16)
        ts_ = torch.tensor([500.0], device = dev)

        def call():
            torch.cuda.synchronize()
            t = time.perf_counter()
            out = model(lat, ts_, refined_text = txt, return_dict = False)[0]
            torch.cuda.synchronize()
            return out, (time.perf_counter() - t) * 1e3
        with torch.no_grad():
            for _ in range(2):
                call()
            times = [call()[1] for _ in range(a.reps)]
            out, _ = call()
        obs["step_ms"], obs["step_ms_all"] = st.median(times), times
        obs["out_finite"] = bool(torch.isfinite(out).all())
        obs["tokens"] = L
        save()

        # 2. in-graph sync timing of the norm modules and _rotate
        ev = {"rms_dim": [], "rms_head": [], "rotate": []}
        orig_rms, orig_rot = M._RMSNorm.forward, M._rotate

        def timed(bucket, fn):
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
            s.record()
            y = fn()
            e.record()
            torch.cuda.synchronize()
            ev[bucket].append(s.elapsed_time(e))
            return y

        def rms_fwd(self, x):
            return timed("rms_head" if x.shape[-1] != 3072 else "rms_dim", lambda: orig_rms(self, x))

        def rot(x, tables):
            return timed("rotate", lambda: orig_rot(x, tables))
        M._RMSNorm.forward, M._rotate = rms_fwd, rot
        try:
            with torch.no_grad():
                _, synced_ms = call()
        finally:
            M._RMSNorm.forward, M._rotate = orig_rms, orig_rot
        obs["ingraph"] = {k: {"calls": len(v), "ms": round(sum(v), 3)} for k, v in ev.items()}
        obs["ingraph_synced_call_ms"] = synced_ms
        save()

        # 3. isolated replay at the real shapes
        def med_ms(fn, iters = 50):
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            r = []
            for _ in range(iters):
                s, e = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                s.record()
                fn()
                e.record()
                e.synchronize()
                r.append(s.elapsed_time(e))
            return st.median(r)
        blk = model.layers[0]
        x = torch.randn((1, L, 3072), generator = g, device = dev).to(torch.bfloat16)
        q = torch.randn((1, L, 24, 128), generator = g, device = dev).to(torch.bfloat16)
        mod = torch.randn((1, 6, 3072), generator = g, device = dev).to(torch.bfloat16)
        shift, scale, gate = mod[:, 0], mod[:, 1], mod[:, 2]
        tables, _ = model.rope.tables(hw, hw, L_txt, dev, torch.bfloat16)
        xi = x[:, : hw * hw]
        nl = a.layers
        rows = {
            "norm1+norm2 (RMSNorm 3072)": (lambda: blk.norm1(x), 2 * nl),
            "q_norm+k_norm (RMSNorm 128)": (lambda: blk.q_norm(q), 2 * nl),
            "adaln modulate": (lambda: x * (1 + scale[:, None]) + shift[:, None], 2 * nl),
            "rope rotate q+k": (lambda: M._rotate(q, tables), 2 * nl),
            "final norm": (lambda: model.final_norm_video(xi), 1),
            "final modulate": (lambda: xi * (1 + scale[:, None]) + shift[:, None], 1),
            "(info) gated residual": (lambda: x + x * gate[:, None], 2 * nl),
        }
        rep = {}
        with torch.no_grad():
            for name, (fn, n) in rows.items():
                ms = med_ms(fn)
                rep[name] = {"ms_per_call": round(ms, 4), "calls": n, "ms_total": round(ms * n, 3)}
        obs["replay"] = rep
        target = sum(v["ms_total"] for k, v in rep.items() if not k.startswith("(info)"))
        obs["replay_target_ms"] = round(target, 3)
        obs["share_replay"] = round(target / obs["step_ms"], 4)
        mod_ms = rep["adaln modulate"]["ms_total"] + rep["final modulate"]["ms_total"]
        ig = sum(v["ms"] for v in obs["ingraph"].values()) + mod_ms
        obs["share_ingraph_plus_replayed_modulate"] = round(ig / obs["step_ms"], 4)
        obs["share_with_gated_residual"] = round((target + rep["(info) gated residual"]["ms_total"]) / obs["step_ms"], 4)
    except Exception as exc:  # noqa: BLE001
        obs["error"] = repr(exc)[:400]
        obs["tb"] = traceback.format_exc()[-2500:]
    obs["seconds"] = round(time.time() - t0, 1)
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
