"""r14b item 3: share of the Krea2RMSNorm ops in one Krea-2 denoiser call (Studio's eager tier), two ways.

1. torch.profiler (CPU + device) over one whole denoiser call. Every ``Krea2RMSNorm`` module call is wrapped in a
   ``record_function("K2RMS::<role>")`` range by forward pre/post hooks. From the exported chrome trace, each runtime
   launch event inside a K2RMS range (same thread) is joined by its correlation id to the device kernel it launched;
   the share is K2RMS kernel time / all kernel time of the call (and / the call's synchronised wall time).
2. Isolated replay: the first input of every distinct (role, shape, dtype) is kept; after the profiled call each is
   replayed through its own module (``module(x)``) with CUDA events, times the per-call count -> ms per denoiser call.
   It is an independent check of (1) that needs no trace attribution.
Observes only; numbers go into the arm record."""
from __future__ import annotations

import json
import os
import statistics
import time


def _role(path: str) -> str:
    p = path.lower()
    for key in ("norm_q", "norm_k", "norm1", "norm2"):
        if p.endswith(key):
            scope = "block" if ".transformer_blocks." in f".{p}." or p.startswith("transformer_blocks") else (
                "text_fusion" if "fusion" in p else "other")
            return f"{scope}.{key}" if key in ("norm1", "norm2") else f"attn.{key}"
    if "final" in p:
        return "final.norm"
    if "text" in p or "context" in p or "txt" in p:
        return "text.norm"
    return "other.norm"


def _norm_modules(dit):
    return [(n, m) for n, m in dit.named_modules() if type(m).__name__ == "Krea2RMSNorm"]


def profile_rms(torch, dit, step: int, run, trace_path: str, replay_iters: int = 20) -> dict:
    from torch.profiler import ProfilerActivity, profile, record_function

    mods = _norm_modules(dit)
    res: dict = {"step": step, "n_modules": len(mods), "roles": {}}
    if not mods:
        res["error"] = "no Krea2RMSNorm module in the denoiser"
        return res
    for n, _ in mods:
        r = _role(n)
        res["roles"][r] = res["roles"].get(r, 0) + 1
    box: dict = {"n": 0, "prof": None, "active": False}
    stack: list = []
    samples: dict = {}  # (role, shape, dtype) -> {"mod": m, "x": tensor, "calls": int}
    handles = []

    def mk_pre(name, mod):
        role = _role(name)

        def pre(m, args):
            if not box["active"]:
                return
            x = args[0] if args else None
            if x is not None and hasattr(x, "shape"):
                key = (role, tuple(x.shape), str(x.dtype))
                s = samples.get(key)
                if s is None:
                    samples[key] = {"mod": mod, "x": x.detach().clone(), "calls": 1}
                else:
                    s["calls"] += 1
            rf = record_function(f"K2RMS::{role}")
            rf.__enter__()
            stack.append(rf)
        return pre

    def post(m, args, out):
        if box["active"] and stack:
            stack.pop().__exit__(None, None, None)

    for name, mod in mods:
        handles.append(mod.register_forward_pre_hook(mk_pre(name, mod)))
        handles.append(mod.register_forward_hook(post))

    def dpre(mod, args, kwargs=None):
        if box["n"] == step:
            torch.cuda.synchronize()
            box["prof"] = profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA])
            box["prof"].__enter__()
            box["active"] = True
            box["t"] = time.perf_counter()

    def dpost(mod, args, out):
        if box["n"] == step and box["prof"] is not None:
            torch.cuda.synchronize()
            box["wall_ms"] = (time.perf_counter() - box["t"]) * 1e3
            box["active"] = False
            box["prof"].__exit__(None, None, None)
        box["n"] += 1

    handles.append(dit.register_forward_pre_hook(dpre))
    handles.append(dit.register_forward_hook(dpost))
    try:
        run()
    finally:
        for h in handles:
            h.remove()
    res.update(calls = box["n"], wall_ms = None if box.get("wall_ms") is None else round(box["wall_ms"], 3))
    if box["prof"] is None:
        res["error"] = "profiled denoiser call not reached"
        return res
    # (1) trace attribution
    try:
        box["prof"].export_chrome_trace(trace_path)
        with open(trace_path, encoding = "utf-8", errors = "replace") as fh:
            tr = json.load(fh)
        evs = tr.get("traceEvents", tr) if isinstance(tr, dict) else tr
        ranges, launches, kernels = [], [], {}
        dev_cats = ("kernel", "gpu_memset", "gpu_memcpy")
        k_total = 0.0
        k_n = 0
        gua: dict = {}
        for e in evs:
            if not isinstance(e, dict) or e.get("ph") != "X":
                continue
            cat = str(e.get("cat", "")).lower()
            name = str(e.get("name", ""))
            if cat == "user_annotation" and name.startswith("K2RMS::"):
                ranges.append((e.get("pid"), e.get("tid"), float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0)),
                               name[7:]))
            elif cat == "gpu_user_annotation" and name.startswith("K2RMS::"):
                gua[name[7:]] = gua.get(name[7:], 0.0) + float(e.get("dur", 0) or 0)
            elif cat in ("cuda_runtime", "cuda_driver", "runtime"):
                corr = (e.get("args") or {}).get("correlation")
                if corr is not None:
                    launches.append((e.get("pid"), e.get("tid"), float(e["ts"]), corr))
            elif cat in dev_cats:
                d = float(e.get("dur", 0) or 0)
                k_total += d
                k_n += 1
                corr = (e.get("args") or {}).get("correlation")
                if corr is not None:
                    kernels.setdefault(corr, []).append((d, name))
        by_role: dict = {}
        cpu_by_role: dict = {}
        names: dict = {}
        ranges.sort(key = lambda r: r[2])
        for pid, tid, t0, t1, role in ranges:
            cpu_by_role[role] = cpu_by_role.get(role, 0.0) + (t1 - t0)
        launches.sort(key = lambda x: x[2])
        import bisect
        lts = [x[2] for x in launches]
        seen = set()
        for pid, tid, t0, t1, role in ranges:
            i = bisect.bisect_left(lts, t0)
            while i < len(launches) and launches[i][2] <= t1:
                lp, lt, _, corr = launches[i]
                i += 1
                if lt != tid or corr in seen:
                    continue
                seen.add(corr)
                for d, kn in kernels.get(corr, []):
                    by_role[role] = by_role.get(role, 0.0) + d
                    names[kn[:90]] = names.get(kn[:90], 0.0) + d
        rms_us = sum(by_role.values())
        res["trace"] = {
            "n_ranges": len(ranges), "n_launch_events": len(launches), "n_device_events": k_n,
            "device_ms": round(k_total / 1e3, 3), "rms_device_ms": round(rms_us / 1e3, 3),
            "rms_share_of_device": round(rms_us / k_total, 5) if k_total else None,
            "rms_share_of_wall": round(rms_us / 1e3 / box["wall_ms"], 5) if box.get("wall_ms") else None,
            "rms_cpu_ms": round(sum(cpu_by_role.values()) / 1e3, 3),
            "by_role_device_ms": {k: round(v / 1e3, 3) for k, v in sorted(by_role.items())},
            "by_role_cpu_ms": {k: round(v / 1e3, 3) for k, v in sorted(cpu_by_role.items())},
            "gpu_user_annotation_ms": {k: round(v / 1e3, 3) for k, v in sorted(gua.items())},
            "rms_kernels_ms": {k: round(v / 1e3, 3) for k, v in sorted(names.items(), key = lambda kv: -kv[1])[:20]},
        }
    except Exception as exc:  # noqa: BLE001
        import traceback
        res["trace_error"] = traceback.format_exc()[-2000:]
    finally:
        try:
            os.remove(trace_path)
        except OSError:
            pass
    # top device kernels of the call, for context
    try:
        rows = []
        for e in box["prof"].key_averages():
            us = getattr(e, "self_device_time_total", None)
            if us is None:
                us = getattr(e, "self_cuda_time_total", 0)
            if us and us > 0:
                rows.append({"name": str(e.key)[:160], "count": int(e.count), "ms": round(us / 1e3, 3)})
        rows.sort(key = lambda r: -r["ms"])
        res["top_ops"] = rows[:40]
    except Exception as exc:  # noqa: BLE001
        res["top_ops_error"] = repr(exc)[:300]
    # (2) isolated replay of every distinct (role, shape, dtype)
    rep = []
    tot = 0.0
    try:
        with torch.no_grad():
            for (role, shape, dt), s in samples.items():
                m, x = s["mod"], s["x"]
                for _ in range(3):
                    m(x)
                torch.cuda.synchronize()
                ts = []
                for _ in range(5):
                    e0, e1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                    e0.record()
                    for _ in range(replay_iters):
                        m(x)
                    e1.record()
                    e1.synchronize()
                    ts.append(e0.elapsed_time(e1) / replay_iters)
                ms = statistics.median(ts)
                tot += ms * s["calls"]
                rep.append({"role": role, "shape": list(shape), "dtype": dt, "calls": s["calls"], "ms_per_call": round(ms, 4),
                            "ms_total": round(ms * s["calls"], 3), "out_dtype": str(m(x).dtype),
                            "weight_dtype": str(getattr(m, "weight", None).dtype) if getattr(m, "weight", None) is not None else None})
        res["replay"] = {"rows": sorted(rep, key = lambda r: -r["ms_total"]), "ms_per_call_total": round(tot, 3),
                         "share_of_wall": round(tot / box["wall_ms"], 5) if box.get("wall_ms") else None,
                         "n_calls": sum(s["calls"] for s in samples.values())}
    except Exception as exc:  # noqa: BLE001
        import traceback
        res["replay_error"] = traceback.format_exc()[-2000:]
    samples.clear()
    return res
