#!/usr/bin/env python3
"""MOSS-Image glue share at the tier Studio's Auto load picks on gfx1151 (real weights, public unsloth/* fetch).

  moss_auto_share.py --backend <tree>/studio/backend --out J [--steps 12] [--size 1024] [--renders 2]

1. Load OpenMOSS-Team/MOSS-Image-SFT through DiffusionBackend with no load kwargs (what the UI's Auto sends; the
   bf16 row fetches from unsloth/MOSS-Image-SFT-FP8). Record status (speed mode / optims, quants, compiled blocks).
2. Render --renders times (1024^2, --steps, guidance 2.5); s/step from synchronised scheduler.step timestamps, and
   every denoiser forward timed with synchronised pre / post hooks. Render 0 pays compile; the last render is timed.
3. The last render's first denoiser call (args + kwargs, grad / inference mode) is kept and replayed directly:
   a. forward_ms at the Auto tier (median of 3) and with ``torch.compiler.set_stance("force_eager")`` (same weights,
      compiled regions run eager) for the eager denominator;
   b. torch.profiler over one Auto-tier forward (when the build has a device tracer): device time per kernel,
      bucketed by name (rsqrt-fused = RMSNorm and whatever Inductor fused into it, rope-like, other Inductor
      elementwise / reduction, GEMM, attention, other);
   c. replay of the glue at the captured token count, eager and torch.compile'd (Inductor, as the compiled blocks
      see it), plus a copy-bandwidth floor of the same bytes: norm1 / norm2 RMSNorm + AdaLN modulate
      ([B, L, 3072], 2 per block), q / k RMSNorm + RoPE ([B, L, 24, 128], 1 pair per block).
   share_compiled = compiled glue x calls / auto forward; headroom = (compiled - floor) x calls / auto forward.
JSON to --out only; never reads a token."""
from __future__ import annotations

import argparse
import json
import logging
import os
import statistics as st
import sys
import time
import traceback

PROMPT = "a red fox sitting in fresh snow at golden hour, detailed fur, shallow depth of field"
SEED = 20261201


class _Keep(logging.Handler):
    KEYS = ("speed", "compile", "quant", "int8", "rocm", "fallback", "refus", "engag", "moss", "triton", "eager")

    def __init__(self):
        super().__init__(level = logging.INFO)
        self.lines: list = []

    def emit(self, record):
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            return
        low = msg.lower()
        if (record.levelno >= logging.WARNING or any(k in low for k in self.KEYS)) and len(self.lines) < 300:
            self.lines.append(f"{record.levelname} {record.name}: {msg[:500]}")


def _bucket(name: str) -> str:
    n = name.lower()
    if n.startswith("triton_") or "triton" in n:
        if "rsqrt" in n:
            return "inductor_rsqrt_fused"
        if "cat" in n and ("neg" in n or "sin" in n or "cos" in n):
            return "inductor_rope_like"
        return "inductor_other"
    if any(k in n for k in ("cijk", "gemm", "gemv", "hipblaslt", "rocblas", "wmma", "matmul", "mm_")):
        return "gemm"
    if any(k in n for k in ("attn", "flash", "fmha", "sdpa", "softmax", "aotriton")):
        return "attention"
    if "rsqrt" in n or "mean" in n or "reduce" in n:
        return "aten_reduce"
    if "elementwise" in n or "vectorized" in n or "copy" in n or "cat" in n:
        return "aten_elementwise"
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--model", default = "OpenMOSS-Team/MOSS-Image-SFT")
    ap.add_argument("--load", default = "{}")
    ap.add_argument("--steps", type = int, default = 12)
    ap.add_argument("--size", type = int, default = 1024)
    ap.add_argument("--renders", type = int, default = 1)
    ap.add_argument("--capture-render", type = int, default = 0)
    ap.add_argument("--guidance", type = float, default = 2.5)
    a = ap.parse_args()
    for k in [k for k in os.environ if "TOKEN" in k]:
        os.environ.pop(k, None)
    sys.path.insert(0, os.path.abspath(a.backend))
    obs: dict = {"args": vars(a)}
    keep = _Keep()
    logging.getLogger().addHandler(keep)
    obs["log_lines"] = keep.lines

    def save():
        with open(a.out, "w", encoding = "utf-8") as fh:
            fh.write(json.dumps(obs, indent = 1, default = str))

    t_all = time.time()
    try:
        import torch

        obs["env"] = {"torch": torch.__version__, "hip": torch.version.hip, "platform": sys.platform,
                      "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None),
                      "sm_count": torch.cuda.get_device_properties(0).multi_processor_count}
        try:
            import triton

            obs["env"]["triton"] = triton.__version__
            obs["env"]["triton_file"] = triton.__file__
            try:
                from triton.backends import backends as _tb

                obs["env"]["triton_backends"] = sorted(_tb.keys())
            except Exception as exc:  # noqa: BLE001
                obs["env"]["triton_backends"] = repr(exc)[:200]
        except Exception as exc:  # noqa: BLE001
            obs["env"]["triton"] = None
            obs["env"]["triton_error"] = repr(exc)[:300]
        save()

        from core.inference.diffusion import DiffusionBackend

        eng = DiffusionBackend()
        t0 = time.perf_counter()
        eng.begin_load(a.model, **json.loads(a.load))
        deadline = time.time() + 5400
        while True:
            p = eng.load_progress() or {}
            if p.get("phase") == "ready":
                break
            if p.get("phase") == "error" or p.get("error"):
                raise RuntimeError(f"load failed: {p.get('error')}")
            if time.time() > deadline:
                raise TimeoutError(str(p))
            time.sleep(0.5)
        obs["load_s"] = round(time.perf_counter() - t0, 1)
        stt = eng.status() or {}
        obs["status"] = {k: stt.get(k) for k in ("repo_id", "dtype", "speed_mode", "speed_optims", "bg_compile",
                                                  "text_encoder_quant", "transformer_quant",
                                                  "transformer_quant_backend", "transformer_quant_backend_reason",
                                                  "attention_backend", "offload_policy", "denoiser_offload",
                                                  "memory_mode", "cfg_batch", "render_engagement")}
        pipe = eng._state.pipe
        tr = pipe.transformer
        obs["blocks_compiled"] = len([m for m in tr.modules() if getattr(m, "_compiled_call_impl", None) is not None])
        obs["n_layers"] = len(tr.layers)
        try:
            from core.inference import diffusion_rocm_compile as RC

            obs["rocm_compile_probe"] = RC.probe_result(0)
        except Exception as exc:  # noqa: BLE001
            obs["rocm_compile_probe"] = repr(exc)[:200]
        save()

        # timers: scheduler steps and denoiser forwards
        step_t: list = []
        sched_cls = type(pipe.scheduler)
        s0 = sched_cls.step

        def step(self, *args, **kw):
            r = s0(self, *args, **kw)
            torch.cuda.synchronize()
            step_t.append(time.perf_counter())
            return r
        sched_cls.step = step
        fwd: list = []
        cap: dict = {}
        pending: list = []

        def pre(mod, args, kwargs):
            torch.cuda.synchronize()
            pending.append(time.perf_counter())
            if cap.get("want") and "args" not in cap:
                cap["args"] = tuple(x.detach().clone() if torch.is_tensor(x) else x for x in args)
                cap["kwargs"] = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()}
                cap["grad"] = torch.is_grad_enabled()
                cap["inference"] = torch.is_inference_mode_enabled()
            return None

        def post(mod, args, kwargs, out):
            torch.cuda.synchronize()
            if pending:
                fwd.append((time.perf_counter() - pending.pop()) * 1e3)
            return None
        h1 = tr.register_forward_pre_hook(pre, with_kwargs = True)
        h2 = tr.register_forward_hook(post, with_kwargs = True)
        renders = []
        for r in range(a.renders):
            if r and "args" in cap:
                obs["note"] = ("renders after the first re-run refine_text outside the transformer forward; "
                               "the ROCm weight pitch pre-hook re-strides text-block weights after their compile")
            step_t.clear()
            fwd.clear()
            cap["want"] = r == a.capture_render
            torch.cuda.synchronize()
            t = time.perf_counter()
            try:
                eng.generate(prompt = PROMPT, seed = SEED, width = a.size, height = a.size, steps = a.steps,
                             guidance = a.guidance)
            except Exception as exc:  # noqa: BLE001 - keep the captured forward for the replay
                obs.setdefault("render_errors", []).append({"r": r, "error": repr(exc)[:600],
                                                            "tb": traceback.format_exc()[-1500:]})
                pending.clear()
                save()
                break
            torch.cuda.synchronize()
            wall = time.perf_counter() - t
            sps = (step_t[-1] - step_t[0]) / (len(step_t) - 1) if len(step_t) >= 3 else None
            renders.append({"r": r, "wall_s": round(wall, 2), "steps_seen": len(step_t),
                            "s_per_step": round(sps, 4) if sps else None, "forwards": len(fwd),
                            "forward_ms_median": round(st.median(fwd[1:] or fwd), 2) if fwd else None,
                            "forward_ms_all": [round(x, 1) for x in fwd[:40]]})
            obs["renders"] = renders
            print("RENDER", json.dumps(renders[-1]), flush = True)
            save()
        h1.remove()
        h2.remove()
        sched_cls.step = s0
        obs["blocks_compiled_after"] = len([m for m in tr.modules()
                                            if getattr(m, "_compiled_call_impl", None) is not None])
        if "args" not in cap:
            raise RuntimeError("no denoiser forward captured")
        args, kwargs = cap["args"], cap["kwargs"]
        obs["captured"] = {"grad": cap["grad"], "inference": cap["inference"],
                           "args": [list(x.shape) if torch.is_tensor(x) else repr(x)[:80] for x in args],
                           "kwargs": {k: (list(v.shape) if torch.is_tensor(v) else repr(v)[:80])
                                      for k, v in kwargs.items()}}
        save()

        def mode():
            return torch.inference_mode() if cap["inference"] else torch.no_grad()

        def call_ms(reps = 3):
            ts = []
            with mode():
                for _ in range(reps):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    tr(*args, **kwargs)
                    torch.cuda.synchronize()
                    ts.append((time.perf_counter() - t) * 1e3)
            return ts
        auto = call_ms(4)[1:]
        obs["auto_forward_ms"] = round(st.median(auto), 2)
        obs["auto_forward_ms_all"] = [round(x, 1) for x in auto]
        save()
        try:
            with torch.compiler.set_stance("force_eager"):
                eg = call_ms(3)[1:]
            obs["eager_forward_ms"] = round(st.median(eg), 2)
            obs["eager_forward_ms_all"] = [round(x, 1) for x in eg]
        except Exception as exc:  # noqa: BLE001
            obs["eager_forward_error"] = repr(exc)[:300]
        save()

        # b. profiler (device tracer may be missing on a build)
        try:
            from torch.profiler import ProfilerActivity, profile

            with mode():
                tr(*args, **kwargs)
                torch.cuda.synchronize()
                with profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    tr(*args, **kwargs)
                    torch.cuda.synchronize()
            per: dict = {}
            for ev in prof.key_averages():
                dt = getattr(ev, "self_device_time_total", None)
                if dt is None:
                    dt = getattr(ev, "self_cuda_time_total", 0)
                if not dt or ev.device_type is None or "cuda" not in str(ev.device_type).lower():
                    continue
                per[ev.key] = per.get(ev.key, 0.0) + dt / 1e3
            tot = sum(per.values())
            buckets: dict = {}
            for k, v in per.items():
                b = _bucket(k)
                buckets[b] = buckets.get(b, 0.0) + v
            obs["profile"] = {"device_ms_total": round(tot, 2),
                              "buckets_ms": {k: round(v, 2) for k, v in sorted(buckets.items(), key = lambda x: -x[1])},
                              "buckets_share": {k: round(v / tot, 4) for k, v in buckets.items()} if tot else {},
                              "top": [(k[:160], round(v, 2), ) for k, v in sorted(per.items(), key = lambda x: -x[1])[:40]],
                              "rsqrt_kernels": [(k[:160], round(v, 2)) for k, v in per.items()
                                                if _bucket(k) == "inductor_rsqrt_fused"][:30]}
        except Exception as exc:  # noqa: BLE001
            obs["profile_error"] = repr(exc)[:400]
        save()

        # c. replay of the glue at the captured token count
        from core.inference import diffusion_moss_image as M

        hidden = args[0] if args and torch.is_tensor(args[0]) else kwargs.get("hidden_states")
        B = int(hidden.shape[0]) if hidden is not None else 1
        hw = a.size // 16
        rt = kwargs.get("refined_text")
        L_txt = int(rt.shape[1]) if torch.is_tensor(rt) else 256
        L = hw * hw + L_txt
        dev = torch.device("cuda")
        g = torch.Generator(device = "cuda").manual_seed(0)
        bf = torch.bfloat16
        x = torch.randn((B, L, 3072), generator = g, device = dev).to(bf)
        q = torch.randn((B, L, 3072), generator = g, device = dev).to(bf)
        k = torch.randn((B, L, 3072), generator = g, device = dev).to(bf)
        mod = torch.randn((B, 6, 3072), generator = g, device = dev).to(bf)
        blk = tr.layers[0]
        tables, _ = tr.rope.tables(hw, hw, L_txt, dev, bf)
        heads = blk.heads

        def norm_mod(x, w, scale, shift):
            y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim = True) + 1e-6)
            return (y.to(x.dtype) * w) * (1 + scale[:, None]) + shift[:, None]

        def qk(q, k, qw, kw, cos, sin):
            def n(t, w):
                t = t.unflatten(-1, (heads, -1))
                y = t.float() * torch.rsqrt(t.float().square().mean(-1, keepdim = True) + 1e-6)
                return y.to(t.dtype) * w
            return M._rotate(n(q, qw), (cos, sin)), M._rotate(n(k, kw), (cos, sin))

        def med_ms(fn, iters = 30):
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
        nl = len(tr.layers)
        w3072 = blk.norm1.weight.detach()
        qw, kw = blk.q_norm.weight.detach(), blk.k_norm.weight.detach()
        cos, sin = tables
        rep: dict = {"tokens": L, "batch": B, "layers": nl}
        with torch.no_grad():
            cnm = torch.compile(norm_mod, dynamic = False)
            cqk = torch.compile(qk, dynamic = False)
            rows = {
                "norm_mod_eager": (lambda: norm_mod(x, w3072, mod[:, 1], mod[:, 0]), 2 * nl),
                "norm_mod_compiled": (lambda: cnm(x, w3072, mod[:, 1], mod[:, 0]), 2 * nl),
                "norm_mod_floor_copy": (lambda: x.clone(), 2 * nl),
                "qk_norm_rope_eager": (lambda: qk(q, k, qw, kw, cos, sin), nl),
                "qk_norm_rope_compiled": (lambda: cqk(q, k, qw, kw, cos, sin), nl),
                "qk_floor_copy": (lambda: (q.clone(), k.clone()), nl),
            }
            for name, (fn, n) in rows.items():
                try:
                    ms = med_ms(fn)
                    rep[name] = {"ms_per_call": round(ms, 4), "calls": n, "ms_total": round(ms * n, 2)}
                except Exception as exc:  # noqa: BLE001
                    rep[name] = {"error": repr(exc)[:300]}
        obs["replay"] = rep

        def tot(*names):
            return sum(rep[n_]["ms_total"] for n_ in names if "ms_total" in rep.get(n_, {}))
        comp = tot("norm_mod_compiled", "qk_norm_rope_compiled")
        eag = tot("norm_mod_eager", "qk_norm_rope_eager")
        floor = tot("norm_mod_floor_copy", "qk_floor_copy")
        af = obs["auto_forward_ms"]
        obs["share"] = {"compiled_glue_ms": round(comp, 2), "eager_glue_ms": round(eag, 2),
                        "floor_ms": round(floor, 2),
                        "share_compiled_of_auto_forward": round(comp / af, 4),
                        "headroom_compiled_minus_floor_of_auto_forward": round((comp - floor) / af, 4)}
        if obs.get("eager_forward_ms"):
            obs["share"]["share_eager_of_eager_forward"] = round(eag / obs["eager_forward_ms"], 4)
        save()
    except BaseException as exc:  # noqa: BLE001
        obs["error"] = repr(exc)[:600]
        obs["tb"] = traceback.format_exc()[-4000:]
    obs["seconds"] = round(time.time() - t_all, 1)
    save()
    print("DONE", json.dumps({k: obs.get(k) for k in ("status", "renders", "auto_forward_ms", "eager_forward_ms",
                                                       "share", "error")}, default = str)[:3000], flush = True)
    os._exit(0)


if __name__ == "__main__":
    main()
