#!/usr/bin/env python3
"""(r14b copy: adds --rms-prof, the Krea2RMSNorm share of one denoiser call, probes/k2w/rms_prof.py.)
(k2w copy of r8/win_arm.py: adds --sdpa-contig (F.scaled_dot_product_attention gets .contiguous() q/k/v, every
arm counts SDPA calls and strided inputs), the speed / compile / ROCm-lever diagnostics after load (k2w_diag) and per
render, and the speed / ROCm lines in the log tap.)
(r8 copy of wintiers/arm.py: adds --prof-whole, a whole extra render under torch.profiler (device activity only) summarised
as memset / memcpy event counts, device ms and bytes from the chrome trace. Also records engine.status() after the timed renders as status_end.)
(wintiers copy: also records engine.status() after the timed renders as status_end.)
One arm in a fresh process: load a family through Studio at its defaults, render the fixed prompt list timed,
then (optionally) a teacher-forced pass. AMD CI copy of scripts/i8def/arm.py: no nvidia-smi sampler, Windows-safe
(no ``resource``, utf-8 text I/O), the INT8 attention log lines and the Triton / compile facts kept in the record,
and the per-call probe (i8probe.py) behind I8AUTO_PROBE.

  python arm.py --root STUDIO_BACKEND --kind image|video --model REPO --tag T --out DIR [--load JSON] [--gen JSON]
                [--prompts 8] [--warmup 1] [--tf none|save|compare] [--tf-ref DIR] [--tf-prompts N]

The arm's attention is set by the caller's environment (UNSLOTH_DIFFUSION_INT8_ATTENTION_KERNEL=0 native, unset auto,
1 forced). Teacher forcing: the save arm stores, at three denoise steps of each prompt (15 / 50 / 85 % of the
distinct timesteps), every tensor input and output of each DiT call; a compare arm replaces that call's tensor inputs
with the saved ones and reports relative L2 and cosine of its output against the saved output.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

PROMPTS_IMAGE = [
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
PROMPTS_VIDEO = [
    "a golden retriever running through a sunny meadow, slow motion, shallow depth of field",
    "waves rolling onto a black sand beach at sunset, aerial drone shot",
    "a chef tossing vegetables in a flaming wok in a busy restaurant kitchen",
    "time lapse of clouds moving over snowy mountain peaks",
    "a paper boat floating down a rain filled street gutter, close up",
    "a hummingbird hovering next to a red flower, macro, slow motion",
    "a steam train crossing a stone bridge in autumn forest, wide shot",
    "a young woman laughing while walking through a busy night market, handheld camera",
    "a koi fish swimming in a clear pond with lily pads, top down view",
    "candles flickering on a birthday cake in a dark room",
]
SEED0 = 20261113


class Sampler(threading.Thread):
    """The process tree's RSS, polled; ``take`` returns and resets the peak (no nvidia-smi on the AMD runners)."""

    def __init__(self, pid: int):
        super().__init__(daemon = True)
        self.pid = pid
        self.rss = 0.0
        self.stop_ev = threading.Event()
        self.start()

    def run(self):
        try:
            import psutil

            proc = psutil.Process(self.pid)
        except Exception:  # noqa: BLE001
            proc = None
        while not self.stop_ev.is_set():
            if proc is not None:
                try:
                    rss = proc.memory_info().rss + sum(c.memory_info().rss for c in proc.children(recursive = True))
                    self.rss = max(self.rss, rss / 2**30)
                except Exception:  # noqa: BLE001
                    pass
            self.stop_ev.wait(0.5)

    def take(self) -> dict:
        out = {"rss_gib": round(self.rss, 3)}
        self.rss = 0.0
        return out


class LogTap:
    """Keeps every log line that mentions INT8 attention or compile (Studio's loggers and stdlib)."""

    def __init__(self):
        import logging

        self.lines: list = []
        tap = self

        class H(logging.Handler):
            def emit(self, record):
                try:
                    msg = record.getMessage()
                except Exception:  # noqa: BLE001
                    return
                if any(x in msg for x in ("int8_attention", "compile", "triton", "Triton", "speed", "tunableop", "miopen",
                                           "pitch", "rocm", "ROCm", "offload", "memory_mode")):
                    tap.lines.append(f"{record.name}: {msg}"[:600])

        root = logging.getLogger()
        root.addHandler(H())


def triton_facts() -> dict:
    out = {}
    try:
        import importlib.metadata as md

        for dist in ("triton", "triton-windows", "pytorch-triton-rocm"):
            try:
                out[dist] = md.version(dist)
            except Exception:  # noqa: BLE001
                pass
    except Exception as exc:  # noqa: BLE001
        out["error"] = repr(exc)[:200]
    try:
        import triton

        out["import"] = triton.__version__
        out["file"] = str(getattr(triton, "__file__", ""))[-120:]
    except Exception as exc:  # noqa: BLE001
        out["import_error"] = repr(exc)[:200]
    return out


def leaves(obj, path = ()):
    import torch

    if torch.is_tensor(obj):
        yield path, obj
    elif isinstance(obj, (list, tuple)):
        for i, x in enumerate(obj):
            yield from leaves(x, path + (i,))
    elif isinstance(obj, dict):
        for k, x in obj.items():
            yield from leaves(x, path + (k,))
    elif hasattr(obj, "to_tuple") and callable(obj.to_tuple):
        yield from leaves(obj.to_tuple(), path + ("t",))


def replace(obj, saved: dict, path = ()):
    import torch

    if torch.is_tensor(obj):
        s = saved.get(path)
        if s is not None and tuple(s.shape) == tuple(obj.shape):
            return s.to(device = obj.device, dtype = obj.dtype)
        return obj
    if isinstance(obj, tuple):
        return tuple(replace(x, saved, path + (i,)) for i, x in enumerate(obj))
    if isinstance(obj, list):
        return [replace(x, saved, path + (i,)) for i, x in enumerate(obj)]
    if isinstance(obj, dict):
        return {k: replace(x, saved, path + (k,)) for k, x in obj.items()}
    return obj


def timestep_of(args, kwargs):
    import torch

    for name in ("timestep", "t", "timesteps", "sigma"):
        v = kwargs.get(name)
        if torch.is_tensor(v):
            return round(float(v.flatten()[0].float()), 4)
    if len(args) > 1 and torch.is_tensor(args[1]):
        return round(float(args[1].flatten()[0].float()), 4)
    return None


class TeacherForcing:
    """Forward hooks on every DiT: probe the calls at the chosen distinct timesteps of each prompt."""

    def __init__(self, dits, mode: str, ref: Path, steps: int, pipe):
        self.dits, self.mode, self.ref, self.pipe = dits, mode, ref, pipe
        n = max(1, int(steps))
        self.picks = sorted({min(n - 1, round(f * (n - 1))) for f in (0.15, 0.5, 0.85)})
        self.handles = []
        self.rows = []
        self.prompt = 0
        self.reset()
        for d, dit in enumerate(dits):
            self.handles.append(dit.register_forward_pre_hook(self._pre(d), with_kwargs = True))
            self.handles.append(dit.register_forward_hook(self._post(d), with_kwargs = True))

    def reset(self):
        self.seen: list = []
        self.count: dict = {}
        self.current = None
        self.probed = 0

    def _key(self, d, t):
        if t not in self.seen:
            self.seen.append(t)
        idx = self.seen.index(t)
        occ = self.count.get((d, t), 0)
        self.count[(d, t)] = occ + 1
        return idx, occ

    def _pre(self, d):
        def hook(module, args, kwargs):
            t = timestep_of(args, kwargs)
            if t is None:
                return None
            idx, occ = self._key(d, t)
            self.current = None
            if idx not in self.picks:
                return None
            name = f"p{self.prompt}_d{d}_s{idx}_o{occ}"
            self.current = (name, idx, occ, d)
            if self.mode == "save":
                saved = {p: x.detach().to("cpu", copy = True) for p, x in leaves((args, kwargs))}
                import torch
                torch.save(saved, self.ref / f"{name}_in.pt")
                return None
            path = self.ref / f"{name}_in.pt"
            if not path.exists():
                self.current = None
                return None
            import torch
            saved = torch.load(path)
            new_args, new_kwargs = replace((args, kwargs), saved)
            return tuple(new_args), new_kwargs
        return hook

    def _post(self, d):
        def hook(module, args, kwargs, output):
            if self.current is None:
                return None
            import torch
            name, idx, occ, dd = self.current
            self.current = None
            outs = [x.detach().float() for _, x in leaves(output)]
            if self.mode == "save":
                torch.save([x.to("cpu", torch.float32) for x in outs], self.ref / f"{name}_out.pt")
            else:
                path = self.ref / f"{name}_out.pt"
                if path.exists():
                    ref = torch.load(path)
                    row = {"name": name, "prompt": self.prompt, "dit": dd, "step": idx, "occ": occ, "leaves": []}
                    for i, (a, r) in enumerate(zip(outs, ref)):
                        r = r.to(a.device)
                        if a.shape != r.shape:
                            row["leaves"].append({"leaf": i, "shape_mismatch": [list(a.shape), list(r.shape)]})
                            continue
                        diff = (a - r).flatten()
                        rel = float(diff.norm() / r.flatten().norm().clamp_min(1e-30))
                        cos = float(torch.nn.functional.cosine_similarity(a.flatten(), r.flatten(), dim = 0))
                        row["leaves"].append({"leaf": i, "numel": a.numel(), "rel_l2": rel, "cos": cos})
                    self.rows.append(row)
            self.probed += 1
            if idx >= max(self.picks) and self.pipe is not None:
                # nothing later is probed: skip the rest of the denoise loop where the pipeline honours it
                try:
                    self.pipe._interrupt = True
                except Exception:  # noqa: BLE001
                    pass
            return None
        return hook

    def close(self):
        for h in self.handles:
            h.remove()


def proc_dump(dits) -> dict:
    """Per attention module of the denoiser: processor class, backend and plain attributes; plus the global flags an
    attention path can leave set."""
    import torch
    out = {}
    for d in dits:
        for name, m in d.named_modules():
            proc = getattr(m, "processor", None)
            if proc is None or not hasattr(proc, "_attention_backend"):
                continue
            attrs = {}
            for k, v in sorted(vars(proc).items()):
                attrs[k] = f"{type(v).__module__}.{type(v).__qualname__}" if k == "_unsloth_stock" else repr(v)[:120]
            out[f"{type(d).__name__}.{name}"] = {
                "cls": f"{type(proc).__module__}.{type(proc).__qualname__}", "attrs": attrs,
                "norm_q": type(getattr(m, "norm_q", None)).__name__,
                "to_out0": type(getattr(m, "to_out", [None])[0]).__name__ if hasattr(m, "to_out") else None}
    return out


def torch_flags() -> dict:
    import torch
    f = {}
    for k in ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled", "cudnn_sdp_enabled"):
        try:
            f[k] = getattr(torch.backends.cuda, k)()
        except Exception as exc:  # noqa: BLE001
            f[k] = repr(exc)[:60]
    for k in ("allow_tf32", "allow_bf16_reduced_precision_reduction", "allow_fp16_reduced_precision_reduction"):
        f["matmul." + k] = getattr(torch.backends.cuda.matmul, k, None)
    f["cudnn.allow_tf32"] = torch.backends.cudnn.allow_tf32
    f["cudnn.benchmark"] = torch.backends.cudnn.benchmark
    f["float32_matmul_precision"] = torch.get_float32_matmul_precision()
    try:
        f["sdp_priority"] = [str(x) for x in torch._C._get_sdp_priority_order()]
    except Exception as exc:  # noqa: BLE001
        f["sdp_priority"] = repr(exc)[:60]
    try:
        from torch._dynamo.utils import counters
        f["dynamo"] = {k: dict(v) for k, v in counters.items() if k in ("stats", "recompiles", "frames")}
    except Exception as exc:  # noqa: BLE001
        f["dynamo"] = repr(exc)[:60]
    return f


def profile_render(torch, dit, step: int, run) -> dict:
    """One render with denoiser call ``step`` under torch.profiler: device time per kernel name (self), call count."""
    from torch.profiler import ProfilerActivity, profile

    box: dict = {"n": 0, "prof": None}

    def pre(mod, args):
        if box["n"] == step:
            torch.cuda.synchronize()
            box["prof"] = profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA])
            box["prof"].__enter__()
            box["t"] = time.perf_counter()

    def post(mod, args, out):
        if box["n"] == step and box["prof"] is not None:
            torch.cuda.synchronize()
            box["wall_ms"] = round((time.perf_counter() - box["t"]) * 1e3, 2)
            box["prof"].__exit__(None, None, None)
        box["n"] += 1

    h1, h2 = dit.register_forward_pre_hook(pre), dit.register_forward_hook(post)
    try:
        run()
    finally:
        h1.remove()
        h2.remove()
    res: dict = {"step": step, "calls": box["n"], "wall_ms": box.get("wall_ms")}
    if box["prof"] is None:
        res["error"] = "profiled call not reached"
        return res
    rows = []
    for e in box["prof"].key_averages():
        us = getattr(e, "self_device_time_total", None)
        if us is None:
            us = getattr(e, "self_cuda_time_total", 0)
        if us and us > 0:
            rows.append({"name": str(e.key)[:200], "count": int(e.count), "ms": round(us / 1e3, 4)})
    rows.sort(key = lambda r: -r["ms"])
    res["device_ms"] = round(sum(r["ms"] for r in rows), 3)
    res["kernels"] = rows[:80]
    return res


def memlog(torch) -> dict:
    """C15-3: what each free-memory reader sees right now: driver free (hipMemGetInfo), total - reserved, Studio's
    trusted_mem_get_info, the WDDM Dedicated + Shared counter sum (Studio's own reader), host available RAM."""
    m: dict = {"t": round(time.time(), 1)}
    gib = 2 ** 30
    try:
        f, t = torch.cuda.mem_get_info()
        r = torch.cuda.memory_reserved()
        m.update(driver_free_gib = round(f / gib, 3), total_gib = round(t / gib, 3), reserved_gib = round(r / gib, 3),
                 allocated_gib = round(torch.cuda.memory_allocated() / gib, 3),
                 total_minus_reserved_gib = round((t - r) / gib, 3))
    except Exception as exc:  # noqa: BLE001
        m["torch_error"] = repr(exc)[:200]
    try:
        from utils.hardware import trusted_mem_get_info
        tf, _ = trusted_mem_get_info()
        m["trusted_free_gib"] = round(int(tf) / gib, 3)
    except Exception as exc:  # noqa: BLE001
        m["trusted_error"] = repr(exc)[:200]
    if sys.platform == "win32":
        try:
            from utils.hardware import hardware as HW
            t0 = time.perf_counter()
            used = HW._rocm_windows_unified_used_bytes()
            m["wddm_read_s"] = round(time.perf_counter() - t0, 3)
            m["wddm_used_gib"] = None if used is None else round(float(used) / gib, 3)
        except Exception as exc:  # noqa: BLE001
            m["wddm_error"] = repr(exc)[:200]
    try:
        import psutil
        m["host_avail_gib"] = round(psutil.virtual_memory().available / gib, 3)
    except Exception as exc:  # noqa: BLE001
        m["host_error"] = repr(exc)[:120]
    return m


def profile_whole(torch, run, trace_path: str) -> dict:
    """One whole render under torch.profiler (CPU + device activity), summarised from the exported chrome trace:
    per class (memset / memcpy / kernel) event count, device ms and bytes where the trace records them."""
    from torch.profiler import ProfilerActivity, profile

    res: dict = {}
    torch.cuda.synchronize()
    t = time.perf_counter()
    with profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        run()
        torch.cuda.synchronize()
    res["wall_s"] = round(time.perf_counter() - t, 3)
    prof.export_chrome_trace(trace_path)
    with open(trace_path, encoding = "utf-8", errors = "replace") as fh:
        tr = json.load(fh)
    evs = tr.get("traceEvents", tr) if isinstance(tr, dict) else tr
    cls: dict = {}
    names: dict = {}
    for e in evs:
        if not isinstance(e, dict) or e.get("ph") != "X":
            continue
        nm = str(e.get("name", ""))
        cat = str(e.get("cat", "")).lower()
        low = nm.lower()
        kind = "memset" if "memset" in low else "memcpy" if "memcpy" in low else None
        if kind is None:
            if cat in ("kernel", "gpu_memset", "gpu_memcpy"):
                kind = "kernel"
            else:
                continue
        side = "device" if cat in ("kernel", "gpu_memset", "gpu_memcpy") or "(device" in low or "dtod" in low.replace(" ", "") \
            else ("runtime" if cat in ("cuda_runtime", "cuda_driver", "runtime") else cat or "other")
        key = f"{kind}:{side}"
        c = cls.setdefault(key, {"n": 0, "ms": 0.0, "bytes": 0})
        c["n"] += 1
        c["ms"] += float(e.get("dur", 0) or 0) / 1e3
        args = e.get("args") or {}
        b = args.get("bytes") or args.get("Bytes") or args.get("size")
        if isinstance(b, (int, float)):
            c["bytes"] += int(b)
        if kind != "kernel":
            nk = f"{key}:{nm[:80]}"
            names[nk] = names.get(nk, 0) + 1
    for c in cls.values():
        c["ms"] = round(c["ms"], 3)
    res["classes"] = cls
    res["names"] = dict(sorted(names.items(), key = lambda kv: -kv[1])[:40])
    res["n_events"] = len(evs)
    try:
        os.remove(trace_path)
    except OSError:
        pass
    return res


def install_sdpa_wrapper(torch, contig: bool) -> dict:
    """Count every F.scaled_dot_product_attention call (and strided q/k/v); with contig, copy them contiguous first."""
    import torch.nn.functional as F
    box = {"calls": 0, "strided": 0, "made_contig": 0, "keys": {}}
    orig = F.scaled_dot_product_attention

    def sdpa(*args, **kw):
        # positional (q, k, v, mask, ...) or diffusers' keyword form (query=, key=, value=, attn_mask=, ...)
        args = list(args)
        names = ("query", "key", "value")
        qkv = [args[i] if i < len(args) else kw.get(n) for i, n in enumerate(names)]
        q, k, v = qkv
        box["calls"] += 1
        strided = not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous())
        if strided:
            box["strided"] += 1
        mask = args[3] if len(args) > 3 else kw.get("attn_mask")
        if len(box["keys"]) < 12:
            key = (f"q{tuple(q.shape)}s{tuple(q.stride())} k{tuple(k.shape)}s{tuple(k.stride())} "
                   f"mask={'none' if mask is None else 'yes'} kw={'query' in kw}")
            box["keys"][key] = box["keys"].get(key, 0) + 1
        if contig and strided:
            box["made_contig"] += 1
            for i, n in enumerate(names):
                if i < len(args):
                    args[i] = args[i].contiguous()
                else:
                    kw[n] = kw[n].contiguous()
        return orig(*args, **kw)

    F.scaled_dot_product_attention = sdpa
    torch.nn.functional.scaled_dot_product_attention = sdpa
    box["last"] = {"calls": 0, "strided": 0, "made_contig": 0}
    return box


def sdpa_take(box: dict) -> dict:
    out = {k: box[k] - box["last"][k] for k in ("calls", "strided", "made_contig")}
    box["last"] = {k: box[k] for k in ("calls", "strided", "made_contig")}
    out["keys"] = dict(box["keys"])
    return out


def lever_state() -> dict:
    """Live state of the ROCm eager levers (TunableOp, MIOpen db, weight pitch) and the Krea-2 prefix attention."""
    out: dict = {}
    try:
        from core.inference import diffusion_rocm_tunableop as T
        st = dict(T._STATE)
        st["owners"] = len(st.get("owners") or ())
        st.pop("snapshot", None)
        out["tunableop"] = {k: str(v)[:160] for k, v in st.items()}
        out["tunableop_active"] = bool(T.is_active())
        try:
            import torch
            tun = torch.cuda.tunable
            out["tunableop_torch"] = {"enabled": bool(tun.is_enabled()), "tuning": bool(tun.tuning_is_enabled()),
                                      "file": str(tun.get_filename())[-160:]}
            try:
                out["tunableop_results_n"] = len(tun.get_results())
            except Exception as exc:  # noqa: BLE001
                out["tunableop_results_n"] = repr(exc)[:80]
        except Exception as exc:  # noqa: BLE001
            out["tunableop_torch"] = repr(exc)[:160]
    except Exception as exc:  # noqa: BLE001
        out["tunableop_error"] = repr(exc)[:200]
    try:
        from core.inference import diffusion_rocm_miopen_db as M
        st = {k: (len(v) if isinstance(v, set) else v) for k, v in M._STATE.items() if k != "snapshot"}
        out["miopen_db"] = {k: str(v)[:160] for k, v in st.items()}
    except Exception as exc:  # noqa: BLE001
        out["miopen_db_error"] = repr(exc)[:200]
    try:
        from core.inference import diffusion_rocm_weight_pitch as W
        out["weight_pitch"] = dict(W.STATS)
    except Exception as exc:  # noqa: BLE001
        out["weight_pitch_error"] = repr(exc)[:200]
    try:
        from core.inference import diffusion_krea2_prefix_kv as K
        out["krea2_prefix_kv"] = dict(K.STATS)
    except Exception as exc:  # noqa: BLE001
        out["krea2_prefix_kv_error"] = repr(exc)[:200]
    return out


def k2w_diag(engine) -> dict:
    """Why the load resolved the speed mode it did: the compile-eligibility inputs, read the same way the load does."""
    d: dict = {}
    try:
        st = engine._state
        fam = getattr(st, "family", None)
        d["family"] = getattr(fam, "name", None)
        for k in ("speed_mode", "speed_optims", "speed_deferred", "speed_auto_compiled", "offload_policy",
                  "memory_mode", "transformer_quant", "attention_backend", "dtype", "kind"):
            d[k] = str(getattr(st, k, None))[:400]
        from core.inference import diffusion_speed as S
        from core.inference.diffusion_device import resolve_diffusion_device_target
        target = resolve_diffusion_device_target()
        d["target"] = {k: str(v) for k, v in target.as_public_dict().items()}
        d["torch_compile_runtime_available"] = bool(S.torch_compile_runtime_available())
        try:
            import triton  # noqa: F401
            d["triton_import"] = "ok"
        except Exception as exc:  # noqa: BLE001
            d["triton_import"] = repr(exc)[:200]
        try:
            from core._msvc_env import crt_headers_reachable
            d["crt_headers_reachable"] = bool(crt_headers_reachable())
        except Exception as exc:  # noqa: BLE001
            d["crt_headers_reachable"] = repr(exc)[:200]
        d["compile_eligible_noprobe"] = bool(S.compile_eligible(target, is_gguf = False, family = fam, probe = False))
        try:
            from core.inference import diffusion_rocm_compile as rc
            d["rocm_block_compile_known"] = str(rc.rocm_block_compile_known(getattr(target, "ordinal", None)))
            d["rocm_compile_allowed"] = bool(rc.rocm_compile_allowed())
        except Exception as exc:  # noqa: BLE001
            d["rocm_compile_error"] = repr(exc)[:200]
        try:
            from core.inference.family_profile import compile_from_render_one_reason
            d["compile_from_render_one"] = str(compile_from_render_one_reason(fam))
        except Exception as exc:  # noqa: BLE001
            d["compile_from_render_one"] = repr(exc)[:200]
        d["fp16_compile_explicit_only"] = bool(S.fp16_compile_explicit_only(target))
        d["rocm_auto_eager"] = str(S.rocm_auto_eager(target)) if hasattr(S, "rocm_auto_eager") else "absent (base tree)"
        for mod, name in (("diffusion_rocm_tunableop", "tunableop"), ("diffusion_rocm_miopen_db", "miopen_db")):
            try:
                import importlib
                m = importlib.import_module(f"core.inference.{mod}")
                d[f"{name}_eligible"] = str(m.eligible(getattr(target, "ordinal", None)))
            except Exception as exc:  # noqa: BLE001
                d[f"{name}_eligible"] = repr(exc)[:200]
        try:
            import torch
            from core.inference import diffusion_rocm_tunableop as T
            if hasattr(torch.cuda, "tunable"):
                d["tunableop_validators"] = {str(k): str(v) for k, v in dict(torch.cuda.tunable.get_validators()).items()}
            arch = T._arch(getattr(target, "ordinal", None))
            d["tunableop_shipped"] = [p.name for p in T.shipped_tables(arch, d.get("tunableop_validators") or {})]
        except Exception as exc:  # noqa: BLE001
            d["tunableop_tables_error"] = repr(exc)[:200]
    except Exception:  # noqa: BLE001
        d["error"] = traceback.format_exc()[-1500:]
    d["levers"] = lever_state()
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required = True)
    ap.add_argument("--kind", default = "image")
    ap.add_argument("--model", required = True)
    ap.add_argument("--tag", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--load", default = "{}")
    ap.add_argument("--gen", default = "{}")
    ap.add_argument("--prompts", type = int, default = 8)
    ap.add_argument("--warmup", type = int, default = 1)
    ap.add_argument("--tf", default = "none")
    ap.add_argument("--tf-ref", default = "")
    ap.add_argument("--tf-prompts", type = int, default = 8)
    ap.add_argument("--save-frames-every", type = int, default = 8)
    ap.add_argument("--prof-whole", default = "", help = "chrome-trace path: one more whole render under torch.profiler")
    ap.add_argument("--sdpa-contig", action = "store_true", help = "SDPA q/k/v made contiguous before the call")
    ap.add_argument("--rms-prof", type = int, default = -1,
                    help = "r14b: after the timed renders, one more render; this denoiser call profiled with every "
                           "Krea2RMSNorm call in its own record_function range, plus an isolated replay (rms_prof.py)")
    ap.add_argument("--prof-step", type = int, default = -1,
                    help = "after the timed renders, one more render with this denoiser call under torch.profiler")
    a = ap.parse_args()
    out = Path(a.out) / a.tag
    out.mkdir(parents = True, exist_ok = True)
    rec = {"tag": a.tag, "model": a.model, "kind": a.kind, "verdict": "running", "renders": [], "warm": [],
           "env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_") or k.startswith("PYTORCH_")}}
    recp = out / "record.json"

    def save():
        recp.write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")

    sampler = Sampler(os.getpid())
    sys.path.insert(0, str(Path(a.root).resolve()))
    try:
        import logging

        import torch

        logging.basicConfig(level = logging.INFO, stream = sys.stdout, format = "LOG %(name)s %(message)s")
        tap = LogTap()
        sdpa = install_sdpa_wrapper(torch, a.sdpa_contig)
        rec["sdpa_contig"] = bool(a.sdpa_contig)
        rec["triton"] = triton_facts()
        from core.inference import diffusion_int8_attention as I8
        rec["triton_available"] = bool(I8.triton_available())
        probe_on = os.environ.get("I8AUTO_PROBE", "") not in ("", "0")
        if probe_on:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import i8probe
            i8probe.install(I8, str(out / "probe.jsonl"))
        try:
            from core.inference import diffusion_int8_attention_dispatch as D
        except Exception as exc:  # noqa: BLE001 - a base tree
            D = None
            rec["dispatch_module"] = repr(exc)
        shapes: dict = {}
        impl0 = I8.int8_attention_impl

        def counted(q, k, v, *rest, **kw):
            key = f"{tuple(q.shape)}x{tuple(k.shape)} {str(q.dtype)[6:]} {q.device}"
            shapes[key] = shapes.get(key, 0) + 1
            return impl0(q, k, v, *rest, **kw)

        I8.int8_attention_impl = counted
        rec["gpu"] = torch.cuda.get_device_name(0)
        rec["cap"] = list(torch.cuda.get_device_capability(0))
        rec["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
        rec["torch"] = torch.__version__
        rec["hip"] = getattr(torch.version, "hip", None)
        import diffusers
        rec["diffusers"] = diffusers.__version__
        load_kw = json.loads(a.load)
        gen_kw = json.loads(a.gen)
        t0 = time.perf_counter()
        if a.kind == "video":
            from core.inference import video as V

            frames_box: dict = {}
            orig = V.VideoBackend._encode_mp4

            def grab(video_frames, fps, audio, pipe, **k):
                frames_box["frames"], frames_box["audio"] = video_frames, audio
                return orig(video_frames, fps, audio, pipe, **k)

            V.VideoBackend._encode_mp4 = staticmethod(grab)
            engine = V.VideoBackend()
        else:
            from core.inference.diffusion import DiffusionBackend

            engine = DiffusionBackend()
        engine.begin_load(a.model, local_files_only = False, **load_kw)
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
        rec["memlog_load"] = memlog(torch)
        rec["load_mem"] = sampler.take()
        st = engine.status() or {}
        rec["status"] = {k: st.get(k) for k in (
            "repo_id", "family", "attention_backend", "transformer_quant", "text_encoder_quant", "speed_mode",
            "memory_mode", "offload_policy", "speed_optims", "resolved", "generation_defaults", "defaults",
            "kind", "dtype", "precision", "cuda_graphs", "transformer_cache", "attention_reason",
            "compiled", "compile")}
        rec["status_multigpu"] = {k: v for k, v in st.items() if any(x in k.lower() for x in ("gpu", "split", "cfg", "placement", "device"))}
        pipe = engine._state.pipe
        from core.inference.diffusion_autoopt.targets import denoiser_dits
        dits = denoiser_dits(pipe)
        rec["dits"] = [type(d).__name__ for d in dits]
        if probe_on:
            i8probe.name_hooks(dits)
        rec["dispatch_status_load"] = D.status(pipe) if D is not None else None
        rec["int8_status_load"] = I8.status(dits[0] if dits else None)
        rec["proc_load"] = proc_dump(dits)
        rec["k2w_diag"] = k2w_diag(engine)
        rec["flags_load"] = torch_flags()
        if os.environ.get("I8DIAG_DROP") == "1":
            # the race lost from load: every raced route gives back / raises past any call, before the first forward
            routes = list(getattr(I8, "_ROUTES", []))
            for _, _, raise_floor in routes:
                raise_floor(10**9)
            rec["diag_dropped"] = len(routes)
            rec["proc_dropped"] = proc_dump(dits)
        print("LOADED", json.dumps({k: rec.get(k) for k in ("load_s", "status", "dits", "dispatch_status_load")},
                                   default = str), flush = True)
        save()
        # generation parameters: Studio's own defaults for this load
        if a.kind == "video":
            dfl = st.get("defaults") or {}
            presets = dfl.get("resolution_presets") or []
            w = gen_kw.pop("width", None) or dfl.get("default_width") or (presets[0][0] if presets else 1280)
            h = gen_kw.pop("height", None) or dfl.get("default_height") or (presets[0][1] if presets else 704)
            params = dict(width = int(w), height = int(h), num_frames = gen_kw.pop("num_frames", dfl.get("num_frames")),
                          fps = gen_kw.pop("fps", dfl.get("fps")), steps = gen_kw.pop("steps", dfl.get("steps")),
                          guidance = gen_kw.pop("guidance", dfl.get("guidance")))
            prompts = PROMPTS_VIDEO
        else:
            dfl = st.get("generation_defaults") or {}
            params = dict(width = gen_kw.pop("width", 1024), height = gen_kw.pop("height", 1024),
                          steps = gen_kw.pop("steps", dfl.get("steps", 9)),
                          guidance = gen_kw.pop("guidance", dfl.get("guidance", 0.0)))
            prompts = PROMPTS_IMAGE
        params.update(gen_kw)
        rec["params"] = params
        print("PARAMS", params, flush = True)
        # stage split: synchronised wall time at the end of the prompt encode and the start of the VAE decode
        marks: dict = {}

        def wrap(obj, name, key, at_end):
            fn = getattr(obj, name, None)
            if fn is None or getattr(fn, "_arm_wrapped", False):
                return
            import functools

            @functools.wraps(fn)
            def w(*x, **k):
                if not at_end:
                    torch.cuda.synchronize()
                    marks.setdefault(key, time.perf_counter())
                r = fn(*x, **k)
                if at_end:
                    torch.cuda.synchronize()
                    marks[key] = time.perf_counter()
                return r

            w._arm_wrapped = True
            try:
                setattr(obj, name, w)
            except Exception:  # noqa: BLE001
                pass

        wrap(pipe, "encode_prompt", "te_end", True)
        vae = getattr(pipe, "vae", None)
        if vae is not None:
            wrap(vae, "decode", "vae_start", False)

        def render(i: int, prompt: str, seed: int, kind: str):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            sampler.take()
            marks.clear()
            n0 = I8.STATS.get("int8", 0)
            t0n = I8.STATS.get("triton", 0)
            nn0 = I8.STATS.get("native", 0)
            r0 = dict(D.ROUTE_STATS) if D is not None else {}
            t = time.perf_counter()
            if a.kind == "video":
                frames_box.clear()
                res = engine.generate(prompt = prompt, seed = seed, **params)
            else:
                res = engine.generate(prompt = prompt, seed = seed, **params)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t
            row = {"i": i, "kind": kind, "seed": seed, "wall_s": round(wall, 3),
                   "alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                   "reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
                   "int8_calls": I8.STATS.get("int8", 0) - n0, "triton_calls": I8.STATS.get("triton", 0) - t0n,
                   "native_calls": I8.STATS.get("native", 0) - nn0, **sampler.take()}
            if D is not None:
                row["route_calls"] = {k: v - r0.get(k, 0) for k, v in D.ROUTE_STATS.items() if v - r0.get(k, 0)}
            row["sdpa"] = sdpa_take(sdpa)
            row["levers"] = lever_state()
            try:
                st_r = engine.status() or {}
                row["speed_mode"] = st_r.get("speed_mode")
                row["speed_optims"] = st_r.get("speed_optims")
            except Exception as exc:  # noqa: BLE001
                row["status_error"] = repr(exc)[:200]
            steps_n = params.get("steps") or 0
            if os.environ.get("R8_MEMLOG_RENDERS"):
                row["memlog"] = memlog(torch)
            te_end, vae_start = marks.get("te_end"), marks.get("vae_start")
            if vae_start is not None:
                row["denoise_s"] = round(vae_start - (te_end if te_end is not None and te_end < vae_start else t), 3)
                row["vae_plus_post_s"] = round(t + wall - vae_start, 3)
                if steps_n:
                    row["s_per_step"] = round(row["denoise_s"] / int(steps_n), 4)
            if te_end is not None:
                row["te_s"] = round(te_end - t, 3)
            return row, res

        def keep_media(row, res, i):
            import numpy as np
            if a.kind == "video":
                fr = frames_box.get("frames")
                if fr is not None:
                    arr = np.stack([np.asarray(f) for f in fr]) if not hasattr(fr, "shape") else np.asarray(fr)
                    if arr.dtype != np.uint8:
                        arr = (np.clip(arr, 0, 1) * 255).round().astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
                    import hashlib
                    row["md5"] = hashlib.md5(np.ascontiguousarray(arr).tobytes()).hexdigest()
                    sub = arr[:: max(1, a.save_frames_every)]
                    np.savez_compressed(out / f"r{i}.npz", frames = sub)
                    row["frames"] = int(arr.shape[0])
                au = frames_box.get("audio")
                if au is not None:
                    try:
                        wav = au[0] if isinstance(au, (tuple, list)) else au
                        wav = wav.detach().float().cpu().numpy() if hasattr(wav, "detach") else np.asarray(wav, dtype = np.float32)
                        np.save(out / f"r{i}_audio.npy", wav.astype(np.float32))
                        row["audio_shape"] = list(wav.shape)
                    except Exception as exc:  # noqa: BLE001
                        row["audio_error"] = repr(exc)[:200]
            else:
                img = res["images"][0]
                if isinstance(img, str):
                    import base64
                    import io

                    from PIL import Image
                    img = Image.open(io.BytesIO(base64.b64decode(img.split(",")[-1])))
                import hashlib
                row["md5"] = hashlib.md5(np.asarray(img.convert("RGB"), dtype = np.uint8).tobytes()).hexdigest()
                img.save(out / f"r{i}.png")

        for j in range(a.warmup):
            row, res = render(-1 - j, prompts[-1 - j], SEED0 + 999 + j, "warm")
            rec["warm"].append(row)
            print("WARM", json.dumps(row), flush = True)
            save()
        for i in range(a.prompts):
            row, res = render(i, prompts[i % len(prompts)], SEED0 + i, "timed")
            keep_media(row, res, i)
            rec["renders"].append(row)
            print("RENDER", json.dumps(row), flush = True)
            save()
        if a.prof_step >= 0 and dits:
            rec["prof"] = profile_render(torch, dits[0], a.prof_step,
                                         lambda: engine.generate(prompt = prompts[0], seed = SEED0 + 77, **params))
            print("PROF", json.dumps({k: v for k, v in rec["prof"].items() if k != "kernels"}), flush = True)
            save()
        if a.rms_prof >= 0 and dits:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import rms_prof
            print("RMS_PROF start", flush = True)
            try:
                rec["rms_prof"] = rms_prof.profile_rms(
                    torch, dits[0], a.rms_prof,
                    lambda: engine.generate(prompt = prompts[0], seed = SEED0 + 79, **params),
                    str(out / "rms_trace.json"))
            except Exception:  # noqa: BLE001
                rec["rms_prof"] = {"error": traceback.format_exc()[-2500:]}
            print("RMS_PROF", json.dumps({k: v for k, v in rec["rms_prof"].items() if k not in ("top_ops",)})[:3000],
                  flush = True)
            save()
        rec["memlog_end"] = memlog(torch)
        if a.prof_whole:
            print("PROF_WHOLE start", flush = True)
            try:
                rec["prof_whole"] = profile_whole(torch, lambda: engine.generate(prompt = prompts[0], seed = SEED0 + 78,
                                                                                **params), a.prof_whole)
            except Exception as exc:  # noqa: BLE001
                rec["prof_whole"] = {"error": traceback.format_exc()[-2000:]}
            print("PROF_WHOLE", json.dumps(rec["prof_whole"])[:2000], flush = True)
            save()
        rec["shapes"] = shapes
        try:
            st_end = engine.status() or {}
            rec["status_end"] = {k: st_end.get(k) for k in (
                "transformer_quant", "speed_mode", "speed_optims", "compiled", "compile", "precision",
                "attention_backend", "cuda_graphs")}
        except Exception as exc:  # noqa: BLE001
            rec["status_end"] = {"error": repr(exc)[:300]}
        rec["proc_end"] = proc_dump(dits)
        rec["flags_end"] = torch_flags()
        rec["dispatch_status"] = D.status(pipe) if D is not None else None
        rec["int8_stats"] = dict(I8.STATS)
        rec["int8_status"] = I8.status(dits[0] if dits else None)
        try:
            rec["dit_devices"] = {type(d).__name__: sorted({str(p.device) for p in d.parameters()}) for d in dits}
            rec["route_cards"] = sorted({str(getattr(m.processor._attention_backend, "cards", None)) for d in dits
                                         for m in d.modules() if hasattr(getattr(m, "processor", None), "_attention_backend")})
        except Exception as exc:  # noqa: BLE001
            rec["dit_devices"] = repr(exc)[:200]
        save()
        if a.tf != "none":
            ref = Path(a.tf_ref)
            ref.mkdir(parents = True, exist_ok = True)
            tf = TeacherForcing(dits, a.tf, ref, int(params.get("steps") or 9), pipe)
            rec["tf_picks"] = tf.picks
            t_tf = time.perf_counter()
            for i in range(a.tf_prompts):
                tf.prompt = i
                tf.reset()
                try:
                    engine.generate(prompt = prompts[i % len(prompts)], seed = SEED0 + i, **params)
                except Exception as exc:  # noqa: BLE001
                    rec.setdefault("tf_errors", []).append(repr(exc)[:300])
                print("TF", i, "probed", tf.probed, flush = True)
                rec.setdefault("tf_probed", []).append(tf.probed)
            tf.close()
            rec["tf_s"] = round(time.perf_counter() - t_tf, 1)
            rec["tf_rows"] = tf.rows
        rec["i8_log"] = tap.lines[-200:]
        rec["verdict"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["verdict"] = "error"
        rec["error"] = repr(exc)[:2000]
        rec["traceback"] = traceback.format_exc()[-6000:]
        print(rec["traceback"], flush = True)
    try:
        rec["i8_log"] = tap.lines[-200:]
    except Exception:  # noqa: BLE001
        pass
    save()
    print("ARM_DONE", a.tag, rec["verdict"], flush = True)
    sampler.stop_ev.set()
    os._exit(0 if rec["verdict"] == "ok" else 3)


if __name__ == "__main__":
    main()
