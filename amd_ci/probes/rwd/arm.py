#!/usr/bin/env python3
"""One fresh process: load Qwen-Image-2.1 through Studio at its defaults, render a fixed (prompt, seed) plan and record
per-stage tensor hashes, then re-run each stage on its own captured inputs to tell per-call from per-process drift.

Per render: sha256 of every tensor the text encoder returns (encode_prompt), of every tensor input and output of every
denoiser call, of the VAE decode input and output, and of the final RGB image (PNG kept). Clones are taken on the
current stream inside the hooks (no host sync mid-render) and hashed after the render.

After the plan (fixed-input repeats, same process): encode_prompt, the denoiser at its first and middle call, the VAE
decode, and the first long INT8 attention call, each re-run on the inputs captured in the last render; plus every
Inductor CachingAutotuner with more than one config (kernel, chosen config), every triton Autotuner cache, and the
TunableOp state.

  python arm.py --root STUDIO_BACKEND --model REPO --tag T --out DIR --gen JSON --plan 0:0,1:1,0:0,1:1 [--warmup 1]
"""
from __future__ import annotations

import argparse
import functools
import gc
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

PROMPTS = [
    "a red fox sitting in fresh snow at dawn, soft golden light, highly detailed fur",
    "a futuristic city skyline at night with neon signs reflected in wet streets",
    "a bowl of ramen with a soft boiled egg, steam rising, studio food photography",
    "an old lighthouse on a rocky cliff during a storm, waves crashing",
    "a watercolor painting of a hummingbird drinking from a purple flower",
    "a cozy wooden cabin interior with a fireplace, bookshelves and a sleeping cat",
    "portrait of an elderly fisherman with a weathered face, dramatic side lighting",
    "a vintage red bicycle leaning against a pastel yellow wall in a sunny street",
    "macro photo of a dew covered spider web in the early morning",
    "an astronaut riding a horse on the surface of mars, cinematic wide shot",
]
SEED0 = 20261113


def leaves(obj, path = ""):
    import torch

    if torch.is_tensor(obj):
        yield path, obj
    elif isinstance(obj, (list, tuple)):
        for i, x in enumerate(obj):
            yield from leaves(x, f"{path}[{i}]")
    elif isinstance(obj, dict):
        for k, x in obj.items():
            yield from leaves(x, f"{path}.{k}")
    elif hasattr(obj, "to_tuple") and callable(obj.to_tuple):
        yield from leaves(obj.to_tuple(), path + ".t")
    elif hasattr(obj, "sample") and not callable(getattr(obj, "sample")):
        yield from leaves(obj.sample, path + ".sample")


def tensor_sha(t) -> str:
    import torch

    x = t.detach()
    if x.is_complex():
        x = torch.view_as_real(x)
    x = x.contiguous().cpu()
    if x.dtype == torch.bool:
        x = x.to(torch.uint8)
    b = x.view(torch.uint8).numpy().tobytes() if x.numel() else b""
    return hashlib.sha256(b + str(tuple(t.shape)).encode() + str(t.dtype).encode()).hexdigest()[:16]


def clone_leaves(obj) -> list:
    return [(p, t.detach().clone()) for p, t in leaves(obj)]


def hash_leaves(pairs) -> dict:
    return {p: tensor_sha(t) for p, t in pairs}


def clone_struct(obj):
    import torch

    if torch.is_tensor(obj):
        return obj.detach().clone()
    if isinstance(obj, tuple):
        return tuple(clone_struct(x) for x in obj)
    if isinstance(obj, list):
        return [clone_struct(x) for x in obj]
    if isinstance(obj, dict):
        return {k: clone_struct(x) for k, x in obj.items()}
    return obj


def timestep_of(args, kwargs):
    import torch

    for name in ("timestep", "t", "timesteps", "sigma"):
        v = kwargs.get(name)
        if torch.is_tensor(v):
            return round(float(v.flatten()[0].float()), 5)
    return None


def autotune_dump() -> dict:
    out: dict = {"inductor": [], "triton": [], "errors": []}
    try:
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    except Exception as exc:  # noqa: BLE001
        CachingAutotuner = None
        out["errors"].append(f"inductor import: {exc!r}"[:200])
    try:
        from triton.runtime.autotuner import Autotuner
    except Exception as exc:  # noqa: BLE001
        Autotuner = None
        out["errors"].append(f"triton import: {exc!r}"[:200])
    n_ind = 0
    for o in gc.get_objects():
        try:
            if CachingAutotuner is not None and isinstance(o, CachingAutotuner):
                n_ind += 1
                cfgs = list(getattr(o, "configs", None) or [])
                if len(cfgs) > 1:
                    name = getattr(getattr(o, "fn", None), "__name__", None) or str(getattr(o, "fn", ""))[:80]
                    chosen = [str(getattr(lc, "config", lc)) for lc in (getattr(o, "launchers", None) or [])]
                    meta = getattr(o, "inductor_meta", {}) or {}
                    out["inductor"].append({"name": name, "n_configs": len(cfgs), "chosen": chosen,
                                            "kernel_name": meta.get("kernel_name"),
                                            "filter": meta.get("force_filter_reduction_configs"),
                                            "heuristic": str(getattr(o, "heuristic_type", ""))})
            elif Autotuner is not None and isinstance(o, Autotuner):
                name = getattr(getattr(o, "base_fn", None), "__name__", None) or str(getattr(o, "fn", ""))[:80]
                cache = {str(k)[:300]: str(v)[:300] for k, v in (getattr(o, "cache", None) or {}).items()}
                out["triton"].append({"name": name, "n_configs": len(getattr(o, "configs", []) or []),
                                      "cache": cache})
        except Exception as exc:  # noqa: BLE001
            if len(out["errors"]) < 5:
                out["errors"].append(repr(exc)[:200])
    out["n_inductor_autotuners"] = n_ind
    out["inductor"].sort(key = lambda r: (str(r["kernel_name"]), str(r["name"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required = True)
    ap.add_argument("--model", required = True)
    ap.add_argument("--tag", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--load", default = "{}")
    ap.add_argument("--gen", default = "{}")
    ap.add_argument("--plan", default = "0:0,1:1,0:0,1:1")
    ap.add_argument("--warmup", type = int, default = 1)
    ap.add_argument("--repeat-n", type = int, default = 3)
    ap.add_argument("--startup", action = "store_true", help = "apply main.py's pre-HIP env defaults (utils.rocm_pal_env) before torch")
    ap.add_argument("--ref", action = "store_true", help = "keep references (no clones) to TE outputs and the VAE input; hash after the render")
    ap.add_argument("--lite", action = "store_true", help = "only TE output, scheduler.step latents, VAE input/output (small clones)")
    ap.add_argument("--no-hooks", action = "store_true", help = "image sha only: no clones, wrappers or repeats")
    a = ap.parse_args()
    out = Path(a.out) / a.tag
    out.mkdir(parents = True, exist_ok = True)
    rec: dict = {"tag": a.tag, "model": a.model, "verdict": "running", "renders": [], "warm": [],
                 "env": {k: v for k, v in os.environ.items()
                         if k.startswith(("UNSLOTH_", "PYTORCH_", "TORCHINDUCTOR_", "HIP", "MIOPEN", "ROCBLAS",
                                          "TRITON", "PAL_", "AMD_"))}}
    recp = out / "record.json"

    def save():
        recp.write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")

    sys.path.insert(0, str(Path(a.root).resolve()))
    rec["startup_applied"] = []
    if a.startup:
        # the same helpers main.py calls at module scope before any torch import
        try:
            import utils.rocm_pal_env as _rpe
            for fn in ("apply_windows_rocm_pal_defaults", "apply_windows_rocm_copy_serialize_default"):
                f = getattr(_rpe, fn, None)
                rec["startup_applied"].append([fn, None if f is None else f()])
        except Exception as exc:  # noqa: BLE001
            rec["startup_error"] = repr(exc)[:300]
    try:
        import logging

        import torch

        logging.basicConfig(level = logging.INFO, stream = sys.stdout, format = "LOG %(name)s %(message)s")
        from core.inference import diffusion_int8_attention as I8

        attn_box: dict = {"capture": False, "args": None, "n": 0}
        impl0 = I8.int8_attention_impl

        def counted(q, k, v, *rest, **kw):
            attn_box["n"] += 1
            if attn_box["capture"] and attn_box["args"] is None and q.dim() >= 3 and max(q.shape) >= 1000:
                attn_box["args"] = (clone_struct((q, k, v) + tuple(rest)), clone_struct(kw))
                attn_box["shape"] = [list(q.shape), list(k.shape), str(q.dtype)]
            return impl0(q, k, v, *rest, **kw)

        if not a.no_hooks and not a.lite and not a.ref:
            I8.int8_attention_impl = counted
        rec["gpu"] = torch.cuda.get_device_name(0)
        rec["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
        rec["torch"] = torch.__version__
        rec["hip"] = getattr(torch.version, "hip", None)
        rec["platform"] = sys.platform
        try:
            import triton
            rec["triton"] = triton.__version__
        except Exception as exc:  # noqa: BLE001
            rec["triton"] = repr(exc)[:100]
        from core.inference.diffusion import DiffusionBackend

        engine = DiffusionBackend()
        t0 = time.perf_counter()
        engine.begin_load(a.model, local_files_only = False, **json.loads(a.load))
        deadline = time.time() + 5400
        while True:
            p = engine.load_progress() or {}
            if p.get("phase") == "ready":
                break
            if p.get("phase") == "error":
                raise RuntimeError(f"load failed: {p.get('error')}")
            if time.time() > deadline:
                raise TimeoutError(str(p))
            time.sleep(0.5)
        torch.cuda.synchronize()
        rec["load_s"] = round(time.perf_counter() - t0, 2)
        rec["render_env"] = {k: os.environ.get(k) for k in ("PAL_DISABLE_SDMA", "AMD_SERIALIZE_COPY", "AMD_SERIALIZE_KERNEL")}
        print("RENDER_ENV", json.dumps(rec["render_env"]), "pid", os.getpid(), flush = True)
        st = engine.status() or {}
        rec["status"] = {k: st.get(k) for k in ("family", "attention_backend", "transformer_quant",
                                                "text_encoder_quant", "speed_mode", "memory_mode", "compiled",
                                                "cuda_graphs", "precision", "dtype")}
        pipe = engine._state.pipe
        from core.inference.diffusion_autoopt.targets import denoiser_dits

        dits = denoiser_dits(pipe)
        rec["dits"] = [type(d).__name__ for d in dits]
        print("LOADED", json.dumps({k: rec.get(k) for k in ("load_s", "status", "dits")}, default = str), flush = True)
        save()

        cur: dict = {"on": False}

        def reset_cur():
            cur.update(sched = [], te = [], dit = [], vae_in = [], vae_out = [], te_call = None, vae_call = None,
                       dit_inputs = {})

        reset_cur()

        def wrap(obj, name, kind):
            fn = getattr(obj, name, None)
            if fn is None:
                return False

            @functools.wraps(fn)
            def w(*x, **k):
                if cur["on"] and kind == "vae":
                    cur["vae_in"].append(list(leaves((x, k))) if a.ref else clone_leaves((x, k)))
                    if not a.lite and not a.ref:
                        cur["vae_call"] = (clone_struct(x), clone_struct(k))
                r = fn(*x, **k)
                if cur["on"]:
                    if kind == "sched":
                        cur["sched"].append(clone_leaves(r))
                    elif kind == "te":
                        cur["te"].append(list(leaves(r)) if a.ref else clone_leaves(r))
                        if not a.lite and not a.ref:
                            cur["te_call"] = (clone_struct(x), clone_struct(k))
                    elif not a.ref:
                        cur["vae_out"].append(clone_leaves(r))
                return r

            w._rwd_orig = fn
            setattr(obj, name, w)
            return True

        rec["wrapped"] = {} if a.no_hooks else {
            "encode_prompt": wrap(pipe, "encode_prompt", "te"),
            "vae.decode": wrap(pipe.vae, "decode", "vae") if getattr(pipe, "vae", None) else False}
        if a.lite:
            rec["wrapped"]["scheduler.step"] = wrap(pipe.scheduler, "step", "sched")

        def pre(d):
            def hook(module, args, kwargs):
                if not cur["on"]:
                    return None
                i = len(cur["dit"])
                cur["dit"].append({"d": d, "t": timestep_of(args, kwargs), "in": clone_leaves((args, kwargs))})
                cur["dit_inputs"][i] = (clone_struct(args), clone_struct(kwargs))
                return None
            return hook

        def post(d):
            def hook(module, args, kwargs, output):
                if not cur["on"] or not cur["dit"]:
                    return None
                cur["dit"][-1]["out"] = clone_leaves(output)
                return None
            return hook

        handles = []
        for d, dit in enumerate([] if (a.no_hooks or a.lite or a.ref) else dits):
            handles.append(dit.register_forward_pre_hook(pre(d), with_kwargs = True))
            handles.append(dit.register_forward_hook(post(d), with_kwargs = True))

        dfl = st.get("generation_defaults") or {}
        gen = json.loads(a.gen)
        params = dict(width = gen.pop("width", 1024), height = gen.pop("height", 1024),
                      steps = gen.pop("steps", dfl.get("steps", 25)), guidance = gen.pop("guidance", dfl.get("guidance")))
        params = {k: v for k, v in params.items() if v is not None}
        params.update(gen)
        rec["params"] = params
        keep_mid: dict = {}

        def render(tag_i, pidx, seed, kind, keep_inputs = False):
            reset_cur()
            cur["on"] = not a.no_hooks
            attn_box["capture"] = keep_inputs
            torch.cuda.synchronize()
            t = time.perf_counter()
            try:
                res = engine.generate(prompt = PROMPTS[pidx], seed = seed, **params)
            finally:
                torch.cuda.synchronize()
                cur["on"] = False
                attn_box["capture"] = False
            wall = time.perf_counter() - t
            row = {"i": tag_i, "kind": kind, "prompt": pidx, "seed": seed, "wall_s": round(wall, 3)}
            row["te"] = [hash_leaves(x) for x in cur["te"]]
            row["dit"] = [{"d": c["d"], "t": c["t"], "in": hash_leaves(c["in"]), "out": hash_leaves(c.get("out", []))}
                          for c in cur["dit"]]
            row["vae_in"] = [hash_leaves(x) for x in cur["vae_in"]]
            row["sched"] = [hash_leaves(x) for x in cur["sched"]]
            row["vae_out"] = [hash_leaves(x) for x in cur["vae_out"]]
            img = res["images"][0]
            if isinstance(img, str):
                import base64
                import io

                from PIL import Image
                img = Image.open(io.BytesIO(base64.b64decode(img.split(",")[-1])))
            import numpy as np

            row["sha"] = hashlib.sha256(np.ascontiguousarray(np.asarray(img.convert("RGB"))).tobytes()).hexdigest()
            if kind == "timed":
                img.save(out / f"r{tag_i}_p{pidx}_s{seed}.png")
            if keep_inputs and not a.lite and not a.ref:
                n = len(cur["dit_inputs"])
                keep_mid.clear()
                for j in sorted({0, n // 2}):
                    if j in cur["dit_inputs"]:
                        keep_mid[j] = (cur["dit_inputs"][j], row["dit"][j]["out"])
                keep_mid["te"] = (cur["te_call"], row["te"][-1] if row["te"] else None)
                keep_mid["vae"] = (cur["vae_call"], row["vae_out"][-1] if row["vae_out"] else None)
            reset_cur()
            return row

        for j in range(a.warmup):
            row = render(-1 - j, len(PROMPTS) - 1 - j, SEED0 + 999 + j, "warm")
            rec["warm"].append(row)
            print("WARM", json.dumps({k: row[k] for k in ("i", "seed", "wall_s", "sha")}), flush = True)
            save()
        plan = [tuple(int(v) for v in tok.split(":")) for tok in a.plan.split(",") if tok]
        for i, (pidx, soff) in enumerate(plan):
            row = render(i, pidx, SEED0 + soff, "timed", keep_inputs = (i == len(plan) - 1))
            rec["renders"].append(row)
            print("RENDER", json.dumps({k: row[k] for k in ("i", "prompt", "seed", "wall_s", "sha")}), flush = True)
            save()
        for h in handles:
            h.remove()

        # fixed-input repeats on the last render's captured inputs
        reps: dict = {}
        with torch.no_grad():
          if not a.no_hooks and not a.lite and not a.ref:
            te_call, te_ref = keep_mid.get("te") or (None, None)
            if te_call is not None:
                f = pipe.encode_prompt._rwd_orig
                got = []
                for _ in range(a.repeat_n):
                    try:
                        got.append(hash_leaves(clone_leaves(f(*clone_struct(te_call[0]), **clone_struct(te_call[1])))))
                    except Exception as exc:  # noqa: BLE001
                        got.append({"error": repr(exc)[:300]})
                reps["te"] = {"in_render": te_ref, "repeats": got}
            for j in [k for k in keep_mid if isinstance(k, int)]:
                (args, kwargs), ref = keep_mid[j]
                got = []
                for _ in range(a.repeat_n):
                    try:
                        o = dits[0](*clone_struct(args), **clone_struct(kwargs))
                        got.append(hash_leaves(clone_leaves(o)))
                    except Exception as exc:  # noqa: BLE001
                        got.append({"error": repr(exc)[:300]})
                reps[f"dit_call{j}"] = {"in_render": ref, "repeats": got}
            vae_call, vae_ref = keep_mid.get("vae") or (None, None)
            if vae_call is not None:
                f = pipe.vae.decode._rwd_orig
                got = []
                for _ in range(a.repeat_n):
                    try:
                        got.append(hash_leaves(clone_leaves(f(*clone_struct(vae_call[0]), **clone_struct(vae_call[1])))))
                    except Exception as exc:  # noqa: BLE001
                        got.append({"error": repr(exc)[:300]})
                reps["vae"] = {"in_render": vae_ref, "repeats": got}
            if attn_box.get("args") is not None:
                (aa, kk) = attn_box["args"]
                got = []
                for _ in range(max(5, a.repeat_n)):
                    try:
                        got.append(hash_leaves(clone_leaves(impl0(*clone_struct(aa), **clone_struct(kk)))))
                    except Exception as exc:  # noqa: BLE001
                        got.append({"error": repr(exc)[:300]})
                reps["int8_attention"] = {"shape": attn_box.get("shape"), "repeats": got}
        torch.cuda.synchronize()
        rec["repeats"] = reps
        rec["int8_attention_calls"] = attn_box["n"]
        rec["autotune"] = autotune_dump()
        try:
            tun = torch.cuda.tunable
            rec["tunableop"] = {"enabled": tun.is_enabled(), "tuning": tun.tuning_is_enabled(),
                                "results": len(tun.get_results() or ()), "file": tun.get_filename()}
        except Exception as exc:  # noqa: BLE001
            rec["tunableop"] = repr(exc)[:200]
        rec["flags"] = {"deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                        "cudnn_benchmark": torch.backends.cudnn.benchmark,
                        "cudnn_deterministic": torch.backends.cudnn.deterministic}
        try:
            from torch._dynamo.utils import counters
            rec["dynamo"] = {k: dict(v) for k, v in counters.items() if k in ("stats", "recompiles", "frames")}
        except Exception as exc:  # noqa: BLE001
            rec["dynamo"] = repr(exc)[:100]
        rec["verdict"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["verdict"] = "error"
        rec["error"] = repr(exc)[:2000]
        rec["traceback"] = traceback.format_exc()[-6000:]
        print(rec["traceback"], flush = True)
    save()
    print("ARM_DONE", a.tag, rec["verdict"], flush = True)
    os._exit(0 if rec["verdict"] == "ok" else 3)


if __name__ == "__main__":
    main()
