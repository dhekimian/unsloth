#!/usr/bin/env python3
"""(r26 ROCm pitch copy: adds pitch_facts and alloc_now_gib. pm_dec02 copy of wintiers/arm.py: records the #20787 Auto-precision decision calls (GUARDS) made during the load,
the device memory kind Studio reads, and a sha256 of every render's pixels / frames.)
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
                if any(x in msg for x in ("int8_attention", "compile", "triton", "Triton")):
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


def _first_type(x):
    if x is None:
        return None
    try:
        return type(x[0]).__name__
    except Exception:  # noqa: BLE001 - a bare Linear (FLUX.2 attention)
        return type(x).__name__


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
                "to_out0": _first_type(getattr(m, "to_out", None))}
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


GUARDS = {
    "core.inference.diffusion": ("te_bf16_auto_wanted", "te_bf16_auto_fits", "auto_bf16_when_resident_reason",
                                 "auto_bf16_when_resident_cap_reason", "_auto_bf16_capability",
                                 "_auto_keeps_bf16_reason", "_auto_quant_eager_reason", "te_bf16_auto_can_fetch"),
    "core.inference.video": ("_auto_seed_yields_to_resident_bf16", "te_bf16_auto_wanted", "te_bf16_auto_fits",
                             "auto_bf16_when_resident_cap_reason", "_auto_bf16_capability"),
}


def _short(v):
    name = getattr(v, "name", None)
    if isinstance(name, str) and not isinstance(v, (str, bytes)):
        return f"<{type(v).__name__} {name}>"
    if hasattr(v, "memory_kind"):
        return f"<{type(v).__name__} kind={getattr(v, 'memory_kind', None)}>"
    if hasattr(v, "offload_policy"):
        mem = getattr(v, "device_memory", None)
        est = getattr(v, "estimates", None) or {}
        return (f"<plan offload={getattr(v, 'offload_policy', None)} kind={getattr(mem, 'memory_kind', None)} "
                f"req={est.get('resident_required_mib')} budget={est.get('safe_device_budget_mib')}>")
    if hasattr(v, "backend") and hasattr(v, "device"):
        return f"<target backend={getattr(v, 'backend', None)} device={getattr(v, 'device', None)}>"
    return repr(v)[:160]


def install_guards(rec):
    """Wrap each named module-level function so every call (args, result) lands in rec['guards'] (observe only)."""
    import importlib

    calls = rec.setdefault("guards", [])
    present = rec.setdefault("guards_present", {})
    for mod_name, names in GUARDS.items():
        try:
            mod = importlib.import_module(mod_name)
        except Exception as exc:  # noqa: BLE001
            present[mod_name] = f"import failed: {exc!r}"[:200]
            continue
        for name in names:
            fn = getattr(mod, name, None)
            present[f"{mod_name}.{name}"] = callable(fn)
            if not callable(fn) or getattr(fn, "_pm_wrapped", False):
                continue

            def make(fn, label):
                def w(*args, **kw):
                    res = fn(*args, **kw)
                    if len(calls) < 400:
                        calls.append({"fn": label, "args": [_short(x) for x in args],
                                      "kw": {k: _short(v) for k, v in kw.items()}, "res": _short(res)})
                    return res
                w._pm_wrapped = True
                return w
            setattr(mod, name, make(fn, f"{mod_name.rsplit('.', 1)[-1]}.{name}"))


def device_facts():
    import torch
    out = {}
    try:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        out["integrated"] = getattr(props, "integrated", None)
        out["is_integrated"] = getattr(props, "is_integrated", None)
        out["total_gib"] = round(props.total_memory / 2**30, 2)
    except Exception as exc:  # noqa: BLE001
        out["props_error"] = repr(exc)[:200]
    try:
        from core.inference import diffusion_memory as DM
        out["cuda_memory_reading"] = [str(x) for x in DM._cuda_memory_reading("cuda")]
    except Exception as exc:  # noqa: BLE001
        out["cuda_memory_reading"] = repr(exc)[:200]
    return out


FUSED_KEYS = ("_unsloth_fused_qkv", "_unsloth_q21_fused_qkv", "_unsloth_q21_dense_gate_up", "_unsloth_moss_fused_qkv")


def pitch_facts(dits) -> dict:
    """ROCm weight pitch observations: pad_weights STATS, every fused record's weight stride and whether its parts
    alias it, and the unique device bytes of every DiT weight plus fused-record tensors (duplicates show here)."""
    import torch
    out: dict = {}
    try:
        from core.inference import diffusion_rocm_weight_pitch as wp
        out["stats"] = dict(wp.STATS)
    except Exception as exc:  # noqa: BLE001
        out["stats"] = repr(exc)[:200]
    storages: dict = {}
    recs = {"n": 0, "fused_padded": 0, "fused_contig": 0, "parts_alias": 0, "parts_separate": 0,
            "parts_padded": 0, "example": None}

    def note(t):
        try:
            if isinstance(t, torch.Tensor) and t.device.type == "cuda" and type(t.data) is torch.Tensor:
                st = t.untyped_storage()
                storages[st.data_ptr()] = st.nbytes()
        except Exception:  # noqa: BLE001
            pass

    for d in dits:
        for p in d.parameters():
            note(p)
        for m in d.modules():
            for k in FUSED_KEYS:
                rec = m.__dict__.get(k)
                if not isinstance(rec, tuple) or not rec:
                    continue
                fused = rec[0]
                fw = fused.weight if isinstance(fused, torch.nn.Linear) else fused
                if not isinstance(fw, torch.Tensor) or fw.dim() != 2 or type(fw.data) is not torch.Tensor:
                    continue
                note(fw)
                recs["n"] += 1
                padded = fw.stride(0) != fw.shape[1]
                recs["fused_padded" if padded else "fused_contig"] += 1
                fptr = fw.untyped_storage().data_ptr()
                for part in rec[1:]:
                    w = getattr(part, "weight", None) if isinstance(part, torch.nn.Module) else None
                    if not isinstance(w, torch.Tensor):
                        continue
                    same = w.untyped_storage().data_ptr() == fptr
                    recs["parts_alias" if same else "parts_separate"] += 1
                    recs["parts_padded"] += int(w.stride(0) != w.shape[1])
                if recs["example"] is None:
                    recs["example"] = {"key": k, "shape": list(fw.shape), "stride": list(fw.stride())}
    out["fused_records"] = recs
    out["unique_weight_gib"] = round(sum(storages.values()) / 2**30, 3)
    out["memory_allocated_gib"] = round(torch.cuda.memory_allocated() / 2**30, 3)
    out["memory_reserved_gib"] = round(torch.cuda.memory_reserved() / 2**30, 3)
    return out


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
    RT = ("PAL_DISABLE_SDMA", "AMD_SERIALIZE_COPY", "AMD_SERIALIZE_KERNEL", "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL")
    rec["rt_env_before_import"] = {k: os.environ.get(k) for k in RT}
    rec["torch_in_modules_before_core_import"] = "torch" in sys.modules
    try:
        # #20915: core.inference applies the Windows ROCm runtime defaults on import (an entry that skips main.py).
        import core.inference  # noqa: F401
        rec["rt_env_after_core_inference"] = {k: os.environ.get(k) for k in RT}
    except Exception as exc:  # noqa: BLE001
        rec["rt_env_after_core_inference"] = {"error": repr(exc)[:300]}
    save()
    try:
        import logging

        import torch

        logging.basicConfig(level = logging.INFO, stream = sys.stdout, format = "LOG %(name)s %(message)s")
        tap = LogTap()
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
        if a.kind == "video":
            import core.inference.video  # noqa: F401
        else:
            import core.inference.diffusion  # noqa: F401
        install_guards(rec)
        DIAG = os.environ.get("AMDCI_DIAG", "1") != "0"
        if DIAG:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import pitchdiag
            pitchdiag.install(rec)
        rec["device_facts"] = device_facts()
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
        rec["load_mem"] = sampler.take()
        st = engine.status() or {}
        rec["status"] = {k: st.get(k) for k in (
            "repo_id", "family", "attention_backend", "transformer_quant", "text_encoder_quant", "speed_mode",
            "memory_mode", "offload_policy", "speed_optims", "resolved", "generation_defaults", "defaults",
            "kind", "dtype", "precision", "cuda_graphs", "transformer_cache", "attention_reason",
            "compiled", "compile")}
        rec["status_all"] = json.dumps(st, default = str)[:40000]
        rec["status_multigpu"] = {k: v for k, v in st.items() if any(x in k.lower() for x in ("gpu", "split", "cfg", "placement", "device"))}
        pipe = engine._state.pipe
        from core.inference.diffusion_autoopt.targets import denoiser_dits
        dits = denoiser_dits(pipe)
        rec["dits"] = [type(d).__name__ for d in dits]
        if DIAG and dits and os.environ.get("AMDCI_STEP_HASH", "1") != "0":
            pitchdiag.step_hooks(dits[0])
        if probe_on:
            i8probe.name_hooks(dits)
        rec["dispatch_status_load"] = D.status(pipe) if D is not None else None
        rec["int8_status_load"] = I8.status(dits[0] if dits else None)
        rec["proc_load"] = proc_dump(dits)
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
            if DIAG:
                pitchdiag.begin(i)
            t = time.perf_counter()
            if a.kind == "video":
                frames_box.clear()
                res = engine.generate(prompt = prompt, seed = seed, **params)
            else:
                res = engine.generate(prompt = prompt, seed = seed, **params)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t
            if DIAG:
                pitchdiag.end()
            row = {"i": i, "kind": kind, "seed": seed, "wall_s": round(wall, 3),
                   "alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                   "reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
                   "alloc_now_gib": round(torch.cuda.memory_allocated() / 2**30, 3),
                   "int8_calls": I8.STATS.get("int8", 0) - n0, "triton_calls": I8.STATS.get("triton", 0) - t0n,
                   "native_calls": I8.STATS.get("native", 0) - nn0, **sampler.take()}
            if D is not None:
                row["route_calls"] = {k: v - r0.get(k, 0) for k, v in D.ROUTE_STATS.items() if v - r0.get(k, 0)}
            te_end, vae_start = marks.get("te_end"), marks.get("vae_start")
            if vae_start is not None:
                row["denoise_s"] = round(vae_start - (te_end if te_end is not None and te_end < vae_start else t), 3)
                row["vae_plus_post_s"] = round(t + wall - vae_start, 3)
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
                    row["sha"] = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
                    row["frames_shape"] = list(arr.shape)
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
                row["sha"] = hashlib.sha256(np.ascontiguousarray(np.asarray(img.convert("RGB"))).tobytes()).hexdigest()
                row["size"] = list(img.size)
                img.save(out / f"r{i}.png")

        for j in range(a.warmup):
            row, res = render(-1 - j, prompts[-1 - j], SEED0 + 999 + j, "warm")
            keep_media(row, res, -1 - j)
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
        rec["repeat"] = []
        for k in range(int(os.environ.get("AMDCI_REPEATS", "2"))):
            row, res = render(100 + k, prompts[0], SEED0, "repeat_of_r0")
            keep_media(row, res, 100 + k)
            rec["repeat"].append(row)
            print("REPEAT", json.dumps(row), flush = True)
            save()
        if DIAG and dits:
            try:
                rec["integrity"] = pitchdiag.integrity(dits[0])
            except Exception as exc:  # noqa: BLE001
                rec["integrity"] = {"error": repr(exc)[:300]}
            print("INTEGRITY", json.dumps(rec["integrity"]), flush = True)
            try:
                rec["gemm"] = pitchdiag.gemm_check(dits[0])
            except Exception as exc:  # noqa: BLE001
                rec["gemm"] = {"error": traceback.format_exc()[-1500:]}
            print("GEMM", json.dumps(rec["gemm"]), flush = True)
            rec["diag"] = pitchdiag.summary()
            save()
        rec["pitch"] = pitch_facts(dits)
        print("PITCH", json.dumps(rec["pitch"], default = str), flush = True)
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
        rec["rt_env_at_end"] = {k: os.environ.get(k) for k in RT}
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
