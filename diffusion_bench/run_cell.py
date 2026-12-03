#!/usr/bin/env python3
"""Run ONE benchmark cell in this process and write <out>/<tag>/record.json (schema v2, schema.py) plus media.

The timing protocol is the same for every backend, so numbers are comparable across Studio (in process or HTTP),
plain diffusers, BlineUI and stable-diffusion.cpp:

  gates          capability (min_compute_cap: an NVIDIA requirement on AMD / Apple / CPU is NOT_RUN unsupported),
                 cooldown (options.cool_to_c), foreign-VRAM idle wait (default on for remote timing targets)
  budget         options.budget / target.simulated_budget_gib: VRAM ballast + simulated total (labelled simulated),
                 host-RAM cap over the whole tree (budget.py)
  load           timing.load_s
  cold           request kind "cold": the warm-up prompt (never in the timed set) with its own seed.
                 timing.first_render_s = its total, timing.cold_s = load_s + first_render_s, timing.first_step_s =
                 submit -> first denoise step of that request; compile_s from Dynamo in process, else derived and
                 named as such
  warmup x W-1   more warm-up renders (kind "warmup"), new seeds
  N new          kind "new": each prompt of the set once with its seed (paired with other cells for quality), media
                 saved; total_s, polled step_s[] (s/step median from step 3), first_step_s, TE / denoise / VAE phases
  short_n pairs  kind "same": a seen prompt with a NEW seed at full steps and at short_steps; timing.step_s_derived =
                 (median long - median short) / (steps - short_steps), flagged when a step cache is on
  concurrency    options.concurrency = N (concurrency.py): instead of the N new / short pairs, after the cold and
                 warm-up renders N client threads (or options.arrival = {"rate_per_min", "process"}: an open loop)
                 send options.requests (default 4 x N images, 2 x N clips) unique new-prompt + seed requests to the
                 one server; per request t_submit / t_start / t_done / queue wait (kind "conc"), and
                 rec["throughput"]: outputs/min over the steady window, p50 / p95 / p99 latency, peak VRAM and clocks
                 over the concurrent window. One untimed concurrent round first (options.concurrency_warmup_rounds,
                 default 1: N warm-up requests at once, so first-time batch shapes compile outside the window).
                 options.cool_to_c also cools right before the window. A backend that
                 cannot be driven concurrently is NOT_RUN (never serialised in the harness)
  telemetry      20 ms NVML sampler: device / own-tree VRAM, process-tree RSS (servers and short-lived sd-cli
                 children included), SM clock, temperature, power, PCIe link (telemetry.py)
  engagement     options.levers {name: expected}: each must show evidence of engaging, else the cell is VOID
  parity         --parity (or options.parity_probe): one render with the parity hooks on (sigmas, denoiser
                 evaluations, initial noise), plus resolved settings and component precision, for parity.py

One process per cell (``matrix.py`` does it): compile caches, allocator state and cuDNN autotuning leak across
cells otherwise. Caches are fresh per cell by default (Inductor, Triton, Studio home under the cell dir);
options.cache = "returning" reuses one shared set per stack, the explicit "returning user" arm. A failing cell
writes verdict BROKEN with the error, never a partial "ok".

Usage:
  python diffusion_bench/run_cell.py --cell '{"tag":"zimg_bf16","backend":"studio","model":"..."}' --out DIR
  python diffusion_bench/run_cell.py --spec diffusion_bench/specs/smoke.json --tag zimg_bf16 --out DIR [--parity]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import budget as B  # noqa: E402
import common as C  # noqa: E402
import schema  # noqa: E402
import telemetry as T  # noqa: E402
import timed_kernels as TK  # noqa: E402
from backends.base import NotSupported, get_backend  # noqa: E402

# Outside every prompt set, so the cold / warm-up renders never share a prompt (or a text-encoder cache entry)
# with a timed render.
WARMUP_PROMPT = ("A plain ceramic mug on a wooden table next to a window, soft morning light, a small plant in the "
                 "background, photographed with a 50mm lens")
WARMUP_SEED = 917_000_003
SAME_SEED_STRIDE = 7919


def _cache_env(cell: dict, out: Path) -> dict:
    """Fresh Inductor / Triton / Studio-home dirs per cell, or the shared "returning" set. Applied to os.environ
    (inherited by every server the backend starts) and options.studio_home (in-process Studio)."""
    opts = cell.setdefault("options", {})
    mode = opts.get("cache") or "fresh"
    # the stack the arm measures (a fake backend emulating one keeps that stack's home), else the backend's
    stack = ((opts.get("arm") or {}).get("stack")) or schema.stack_of(cell.get("backend")) or "x"
    # absolute (a server runs with its own cwd); a launcher's per-cell fresh root (DBENCH_FRESH_CACHE_ROOT,
    # vm_driver) wins over the cell dir; the fresh root is removed after the cell (_drop_fresh_cache)
    fresh = Path(os.environ.get("DBENCH_FRESH_CACHE_ROOT") or (out / "_cache")).resolve()
    ret_base = (C.WS / "temp" / "diffusion_bench" / "returning" / stack).resolve()
    key = re.sub(r"[^A-Za-z0-9._-]", "_", str(opts["cache_key"]))[:120] if opts.get("cache_key") else None
    root = (ret_base / key if key else ret_base) if mode == "returning" else fresh
    launch = opts.get("returning_launch") if mode == "returning" else None
    if mode == "returning" and key and launch == 1 and root.is_relative_to(ret_base) and root != ret_base:
        # a planned returning set (plan.py: launch 1 primes and is discarded, launches 2.. are recorded) starts
        # from an empty home, so launch 2 really is the second launch on it
        shutil.rmtree(root, ignore_errors = True)
    dirs = {"TORCHINDUCTOR_CACHE_DIR": str(root / "inductor"), "TRITON_CACHE_DIR": str(root / "triton")}
    for k, v in dirs.items():
        if not (cell.get("env") or {}).get(k):
            os.environ[k] = v
            Path(v).mkdir(parents = True, exist_ok = True)
    if not opts.get("studio_home"):
        opts["studio_home"] = str(root / "studio_home")
    if mode == "returning" and not opts.get("bline_user_dir"):
        # the baseline UI's own persistent state (its user directory) is kept across launches the same way
        opts["bline_user_dir"] = str(root / "bline_user")
    return {"mode": mode, "inductor": os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
            "triton": os.environ.get("TRITON_CACHE_DIR"), "studio_home": opts["studio_home"],
            "fresh_root": str(root) if mode != "returning" else None,
            "returning_root": str(root) if mode == "returning" else None, "key": key, "launch": launch,
            "last": bool(opts.get("returning_last")) if mode == "returning" else None}


def _clear_verdict_caches(cell: dict) -> dict:
    """Empty Studio's persisted kernel verdicts (<studio home>/cache/diffusion_*: the CUTLASS / INT8 attention race
    results, compile and tactic caches) before the load, so a cached verdict cannot hide a cold-path regression. Only
    inside the home this run's server / engine uses; an attached server's home is outside our control."""
    opts = cell.get("options") or {}
    if opts.get("base_url") or os.environ.get("DIFFUSION_BENCH_STUDIO_URL"):
        return {"state": "unverified", "why": "attached server: its Studio home is not ours to clear"}
    home = opts.get("studio_home")
    if not home:
        return {"state": "unverified", "why": "no options.studio_home"}
    cache = Path(home).resolve() / "cache"
    found = sorted(p for p in cache.glob("diffusion_*")) if cache.is_dir() else []
    for p in found:
        if p.parent != cache:  # only direct children of this home's cache dir
            continue
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p, ignore_errors = True)
        else:
            p.unlink(missing_ok = True)
    left = sorted(p.name for p in cache.glob("diffusion_*")) if cache.is_dir() else []
    return {"state": "empty" if not left else "not_empty", "home": str(Path(home).resolve()),
            "cleared": [p.name for p in found], "left": left}


def _timed_kernels(backend, chunks: list, n_pre: int, n_timed: int, steps: int, race) -> dict:
    """timed_kernels.evidence for this run: the launched server's own log (HTTP), else the engine's captured lines
    with this process's render markers (in-process). Never raises: a missing source is recorded as such."""
    try:
        log = getattr(getattr(backend, "server", None), "log", None)
        if log and Path(log).is_file():
            text, src = Path(log).read_text(errors = "replace"), f"server log {log}"
        elif chunks:
            text, src = TK.marked_log(chunks), "in-process log tap"
        else:
            return {"incomplete": "no server log and no captured log lines", "race_status_raw": race}
        ev = TK.evidence(text, n_pre, n_timed, steps = steps, race_status = race)
        ev["log_source"] = src
        return ev
    except Exception as exc:  # noqa: BLE001 - evidence failure is recorded, the preflight row fails closed on it
        return {"incomplete": f"{type(exc).__name__}: {str(exc)[:200]}"}


def load_gpu_ids(cell: dict) -> list:
    """The devices a Studio load spreads over (options.gpu_ids / options.load.gpu_ids), [] when not set."""
    o = cell.get("options") or {}
    ids = o.get("gpu_ids") if o.get("gpu_ids") is not None else (o.get("load") or {}).get("gpu_ids")
    if isinstance(ids, (int, str)):
        ids = [x for x in str(ids).split(",") if x.strip()]
    return [str(x).strip() for x in ids or []]


def memory_scope(rec: dict, cell: dict, device) -> None:
    """What the memory figures cover: host = the SUM of each tree process's RSS (shared pages count once per process:
    not PSS); VRAM = the one device the sampler reads. A load split over several gpu_ids leaves the others
    unmeasured: memory.vram_split_unmeasured names them and report.py lists it under could-not-test."""
    mem = rec["memory"]
    mem["rss_kind"] = "sum of per-process RSS over the process tree (not PSS)"
    mem["vram_device"] = None if device is None else str(device)
    ids = load_gpu_ids(cell)
    if len(ids) > 1:
        mem["vram_split_unmeasured"] = [i for i in ids if i != str(device)] or ids[1:]


def vram_source(rec: dict, sampler, backend) -> None:
    """memory.vram_source: the backend's own reading (e.g. "mps_driver") when the sampler used it, else the device
    sampler's source; on the Metal target with no reading at all, an explicit UNAVAILABLE with the reason (the stack
    exposes no Metal device memory: a server's /system_stats reports system RAM for MPS). Elsewhere a missing metric
    stays missing, and schema.problems VOIDs an ok record without it."""
    mem = rec["memory"]
    has = any(mem.get(k) is not None for k in ("peak_vram_own_gib", "peak_vram_over_base_gib", "peak_vram_device_gib"))
    if getattr(sampler, "fallback_hits", 0) and mem.get("peak_vram_own_gib") is not None:
        mem["vram_source"] = getattr(backend, "vram_source", None) or "backend"
    elif has:
        # the reader that measured it (nvml, nvidia-smi, amdgpu_sysfs, amd-smi, rocm-smi, wddm_pdh,
        # torch_mem_get_info, fake): any measured value counts, whichever source gave it
        mem["vram_source"] = getattr(sampler, "device_source", None) or sampler.source
    elif schema.metal_target(rec):
        mem["vram_source"] = "unavailable"
        mem["vram_unavailable_reason"] = (f"{schema.stack_of((rec.get('cell') or {}).get('backend')) or 'stack'} "
                                          "reports no Metal device memory on this target (no NVML / SMI on macOS)")


def _drop_fresh_cache(rec: dict) -> None:
    """Remove a fresh cell's own cache root (only the path this run created / was given for this cell), and a
    planned returning set's home after its last launch (a primed Studio home holds multi-GiB prequant caches)."""
    cache = rec.get("cache") or {}
    if cache.get("mode") == "returning" and cache.get("last") and cache.get("key") and cache.get("returning_root"):
        ret = Path(cache["returning_root"])
        if ret.parent.parent.name == "returning" and ret.name == cache["key"]:
            shutil.rmtree(ret, ignore_errors = True)
        return
    root = cache.get("fresh_root")
    if not root:
        return
    given = os.environ.get("DBENCH_FRESH_CACHE_ROOT")
    if Path(root).name == "_cache" or (given and Path(given).resolve() == Path(root)):
        shutil.rmtree(root, ignore_errors = True)


# Environment a launcher (targets/vm_driver.py, the tester bundle's run_tester.py, the AMD workflow) sets for every
# cell: read here, recorded in the record (``launcher``), never needed when run by hand.
LAUNCHER_ENV = ("DBENCH_START_TEMP_C", "DBENCH_GPU_LABEL", "DBENCH_SCRIPTS_SHA", "DBENCH_PLAN_SHA256",
                "DBENCH_NO_PROFILER")


def launcher_env() -> dict:
    return {k: os.environ.get(k) for k in LAUNCHER_ENV if os.environ.get(k) not in (None, "")}


def _gates(cell: dict, device, log) -> dict:
    opts = cell.get("options") or {}
    out: dict = {}
    # options.cool_to_c wins; the tester / VM launcher's start-temperature gate (DBENCH_START_TEMP_C) otherwise
    cool = opts.get("cool_to_c") or os.environ.get("DBENCH_START_TEMP_C")
    if cool:
        out["cooldown"] = T.cooldown(device, float(cool), log = log)
    target = (opts.get("target") or {}).get("name") or ""
    fw = opts.get("foreign_wait")
    if fw is None:  # on for remote timing targets; the fake backend never touches a GPU; Metal has no NVML / SMI
        fw = {} if target and not target.startswith(("local", "cpu", "mac:")) and cell.get("backend") != "fake" else False
    if fw is not False and device is not None:
        fw = dict(fw or {})
        out["foreign"] = T.foreign_idle_wait(device, T.tree_pids([os.getpid()]),
                                             max_foreign_mib = int(fw.get("max_foreign_mib", 1024)),
                                             hold_s = float(fw.get("hold_s", 5)),
                                             timeout_s = float(fw.get("timeout_s", 900)), log = log,
                                             max_util = fw.get("max_util", 10))
    gates = [g.get("gate") for g in out.values()]
    # a gate that could not run (no NVML / smi reading) is "unavailable", never summarised as ok
    out["gate"] = "timeout" if "timeout" in gates else ("unavailable" if "unavailable" in gates
                                                        else ("ok" if gates else "none"))
    return out


def _phases(t0: float, t1: float, steps: list, phase: dict, step_med) -> dict:
    """TE / denoise / VAE split of one request. Phase marks (sampler start / end) win; else the polled steps, with
    the first step's start estimated as its timestamp minus one median step."""
    if "denoise_start" in phase:
        ds = phase["denoise_start"]
        de = phase.get("denoise_end") or (steps[-1][2] if steps else None)
        if de is not None:
            return {"te_s": round(ds - t0, 4), "denoise_s": round(de - ds, 4), "vae_s": round(t1 - de, 4),
                    "source": "phase_marks"}
    if len(steps) >= 2 and step_med:
        ds = steps[0][2] - step_med
        return {"te_s": round(max(0.0, ds - t0), 4), "denoise_s": round(steps[-1][2] - ds, 4),
                "vae_s": round(t1 - steps[-1][2], 4), "source": "poll"}
    return {"te_s": None, "denoise_s": None, "vae_s": None, "source": None}


def _parity_from(backend, dump: Path | None, t0: float, t1: float) -> dict:
    ev = {}
    if hasattr(backend, "parity_evidence"):
        ev = backend.parity_evidence() or {}
    if not ev and dump is not None:
        sys.path.insert(0, str(B.SHIM))
        import dbench_hooks

        ev = dbench_hooks.summarize(dbench_hooks.read_events(dump, t0, t1))
        ev["source"] = "hooks"
    elif ev:
        ev["source"] = "backend"
    return ev


def _compile_s(backend=None) -> tuple:
    """(seconds, source). In process: torch._dynamo's own compile metrics. A server backend (BlineUI, Studio HTTP,
    sd.cpp) compiles in another process: its own ``compile_s()`` figure when it has one (server log), else
    (None, None), so the report falls back to the cell's first-vs-steady delta (compile_s_derived) or prints
    UNAVAILABLE, never this driver's 0.0."""
    if backend is not None and not getattr(backend, "in_process", True):
        fn = getattr(backend, "compile_s", None)
        try:
            v = fn() if callable(fn) else None
        except Exception:  # noqa: BLE001
            v = None
        return (round(float(v), 3), "server log") if v is not None else (None, None)
    torch = sys.modules.get("torch")
    if torch is None:
        return None, None
    try:
        from torch._dynamo.utils import compilation_time_metrics as m
    except Exception:  # noqa: BLE001
        return None, None
    keys = [k for k in m if "compile_inner" in k or k == "entire_frame_compile"]
    if not keys:
        return (0.0, "dynamo") if "torch._dynamo" in sys.modules else (None, None)
    return round(sum(sum(m[k]) for k in keys[:1]), 3), "dynamo"


def _settings(cell: dict, backend, rec: dict) -> list:
    """The planner's cell settings (plan.card_to_cell) as each backend honoured them: {key: {requested, applied,
    where}}; returns contradictions (a setting the stack reports differently = VOID: it measured something else)."""
    o = cell.get("options") or {}
    st = rec.get("status_after") or rec.get("status") or {}
    st = st if isinstance(st, dict) else {}
    out, bad = {}, []

    def put(key, applied, where):
        out[key] = {"requested": o.get(key), "applied": applied, "where": where}

    stack = (rec.get("arm") or {}).get("stack")
    if stack == "studio":
        put("studio_src", (rec.get("revisions") or {}).get("studio") or o.get("studio_src"), "backend setup_studio tree")
        put("speed_mode", st.get("speed_mode"), "Studio status.speed_mode")
        if str(o.get("speed_mode")) == "default" and st.get("speed_mode") not in (None, "", "default"):
            # "default" asks for what a user gets with no choice; Studio resolving it to another tier on this card
            # (a family outside the tier system, an offloaded load that declines the compiled profile) IS that, so
            # it is measured and labelled. An explicit tier Studio did not run stays a contradiction (below).
            out["speed_mode"]["flag"] = f"Studio's default resolved to {st['speed_mode']!r} on this load"
        elif o.get("speed_mode") not in (None, "") and st.get("speed_mode") not in (None, "") and \
                str(st["speed_mode"]) != str(o["speed_mode"]):
            bad.append(f"speed_mode requested {o['speed_mode']!r}, Studio ran {st['speed_mode']!r}")
        elif o.get("speed_mode") not in (None, "") and st and st.get("speed_mode") in (None, ""):
            out["speed_mode"]["flag"] = "not reported by Studio status: the tier that ran is unproven"
        put("generate", sorted((o.get("generate") or {}).keys()), "generate() keywords")
        # the tier Studio RESOLVED (compiled or eager, CUDA graph, INT8 attention, quant, cache): what the report
        # labels, splits and compares, whatever was requested
        tier = C.resolved_tier(st)
        rec["resolved_tier"] = None if tier is None else {**tier, "requested": o.get("speed_mode")}
    elif stack in ("blineui", "sdcpp"):
        put("family", st.get("family") or o.get("family"), f"{stack} graph / flag family")
        if o.get("staged_files"):
            # mirror copies the driver verified against the official checkpoint (mirror.py): which and how
            rec["staged_files"] = o["staged_files"]
        names = getattr(backend, "names", None) or {}
        put("files", {k: (Path(v).name if isinstance(v, str) else v) for k, v in (names or o.get("files") or {}).items()},
            "files linked for the server")
        if stack == "blineui":
            graph = getattr(backend, "graph", None) or {}
            wd = sorted({n["inputs"]["weight_dtype"] for n in graph.values() if isinstance(n, dict)
                         and isinstance((n.get("inputs") or {}).get("weight_dtype"), str)})
            put("weight_dtype", wd or None, "UNETLoader weight_dtype in the submitted graph")
            if o.get("weight_dtype") not in (None, "default") and wd and o["weight_dtype"] not in wd:
                bad.append(f"weight_dtype requested {o['weight_dtype']!r}, graph has {wd}")
            put("cache_bust", st.get("cache_bust") or o.get("cache_bust", "all"), "bline_graphs.apply_nonce nodes")
            put("template", o.get("template"), "recorded only: the registered graph is the template's recipe "
                                               "(models card bline.template / template_sha)")
    if cell.get("budget_gib") is not None:
        put("budget_gib", ((rec.get("memory") or {}).get("budget") or {}).get("gib"), "budget.py (simulated)")
        out["budget_gib"]["requested"] = cell.get("budget_gib")
    rec["settings"] = out
    return bad


def _engagement(cell: dict, backend, rec: dict) -> None:
    levers = dict((cell.get("options") or {}).get("levers") or {})
    eng = rec["engagement"]
    eng["status_after"] = rec.get("status_after")
    for name, expected in levers.items():
        try:
            engaged, evidence = backend.lever_evidence(name, expected)
        except Exception as exc:  # noqa: BLE001
            engaged, evidence = None, f"evidence lookup failed: {exc}"
        eng["levers"][name] = {"requested": expected, "engaged": engaged, "evidence": evidence}
    lines = getattr(backend, "engaged_lines", None)
    if callable(lines):
        eng["bline_log_lines"] = lines()[:50]
    if (rec.get("arm") or {}).get("stack") == "studio" or cell.get("backend") in ("studio", "studio_http"):
        # the lever fingerprint: what this load engaged, under the Studio lever guard's profile ids and lever names
        # (levers.py); report.py diffs it against the golden and against the same cell of an earlier round
        try:
            import levers  # noqa: PLC0415

            tap = getattr(backend, "lever_lines", None)
            eng["fingerprint"] = levers.fingerprint(rec.get("status_after") or rec.get("status"),
                                                    tap() if callable(tap) else [], rec.get("gpu"),
                                                    rec.get("target"), None, cell)
        except Exception as exc:  # noqa: BLE001 - a fingerprint never fails a render
            eng["fingerprint"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}", "levers": None}


def run(cell: dict, out_root: Path, quiet: bool = False, parity: bool = False, mem_block: dict | None = None) -> dict:
    cell = C.expand_env(cell)
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # torch indices == NVML / nvidia-smi indices
    import extnames  # noqa: PLC0415

    for key, value in extnames.ext_env({str(k): v for k, v in (cell.get("env") or {}).items()}).items():
        os.environ[key] = str(value)  # a variable the real package reads keeps its real spelling (public copy)
    opts = cell.setdefault("options", {})
    if (opts.get("arm") or {}).get("purpose") == "trial" and opts.get("concurrency"):
        # an older plan's trial: one single-client render, not an N-client window
        for k in C.CONCURRENT_OPTION_KEYS:
            opts.pop(k, None)
    ci_dropped = None
    if os.environ.get("CI") and not opts.get("keep_ci_env") and "CI" not in (cell.get("env") or {}):
        ci_dropped = os.environ.pop("CI")  # CI=true flips torch's functorch aliasing checks on AMD runners
    if not cell.get("keep_tokens"):
        C.scrub_tokens()
    if parity or opts.get("parity_probe"):
        parity = True
        cell.update({"n": 1, "short_n": 0, "warmup": 1})
    out = out_root / cell["tag"]
    out.mkdir(parents = True, exist_ok = True)
    rec = schema.new_record(cell)
    rec.update({"backend": cell["backend"], "renders": [], "long": [], "short": []})
    rec["mode"] = "parity" if parity else "timed"
    say = (lambda m: None) if quiet else (lambda m: C.log(f"[{cell['tag']}] {m}"))
    device = C.visible_gpu()
    rec["cache"] = _cache_env(cell, out)
    rec["env_flags"] = {"CI_dropped": ci_dropped, "CUDA_DEVICE_ORDER": os.environ.get("CUDA_DEVICE_ORDER"),
                        "no_profiler": bool(os.environ.get("DBENCH_NO_PROFILER"))}
    rec["launcher"] = launcher_env()
    rec["revisions"]["scripts_sha"] = C.scripts_sha()
    rec["revisions"]["plan_sha256"] = os.environ.get("DBENCH_PLAN_SHA256") or None
    if os.environ.get("DBENCH_GPU_LABEL"):
        rec["gpu"]["label"] = os.environ["DBENCH_GPU_LABEL"]
    ident = T.identity(device)
    rec["gpu"].update({k: ident.get(k) for k in ("name", "uuid", "driver", "pcie_gen", "pcie_width", "cc")})
    rec["gpu"].update({k: ident.get(k) for k in ("pcie_gen_max", "pcie_width_max", "total_mib", "source")})
    ok, why = C.capability_gate(cell.get("min_compute_cap"), ident if ident.get("source") != "none" else None, device)
    if not ok:
        rec.update({"verdict": "NOT_RUN", "reason": why, "phase": "gate"})
        C.write_record(out, rec)
        say(f"NOT_RUN: {why}")
        return rec
    b = B.spec(cell)
    ballast = None
    backend = None
    sampler = None
    # absolute (resolved against this driver's cwd): the hooks write it from servers that run with their own cwd
    dump = (out / "_parity.jsonl").resolve() if parity else None
    if dump is not None:
        dump.unlink(missing_ok = True)
    try:
        rec["gate"] = _gates(cell, device, say)
        idle = T.device_used_mib(device)
        target_free = B.ballast_target_mib(b, idle)
        if target_free is not None and device is not None:
            ballast = B.Ballast(target_free, device, python = (opts.get("budget") or {}).get("python")).start()
            say(f"ballast: {ballast.got_free_mib:.0f} MiB free (target {target_free})")
        rec["memory"]["budget"] = B.record_block(b, ballast, mem_block or {"mem_max": b.get("mem_max"),
                                                                           "applied": False}, idle)
        # per mechanism: the simulated mem_get_info total is a Python shim, so a C++ server (sd.cpp) gets only the
        # ballast; "simulated" alone would read as both applied
        rec["memory"]["budget"]["ballast_applied"] = ballast is not None
        rec["memory"]["budget"]["sim_total_applied"] = bool(b.get("sim_total_gib")) and \
            schema.stack_of(cell.get("backend")) != "sdcpp"
        hooks = B.install_in_process(b, str(dump) if dump else None)
        if hooks:
            rec["hooks"] = hooks
        cls = get_backend(cell["backend"])
        if opts.get("concurrency") and not getattr(cls, "concurrent", False):
            raise NotSupported(f"backend {cell['backend']} has no concurrent client path (options.concurrency "
                               f"{opts['concurrency']}): not serialised in the harness")
        backend = cls(cell, out)
        backend.server_env = B.child_env(dict(os.environ), b, str(dump) if dump else None)
        sampler = T.Sampler(device, root_pids = lambda: [os.getpid()] + list(backend.extra_pids() or []),
                            exclude_pids = lambda: [ballast.pid] if ballast else [],
                            own_vram_fallback = getattr(backend, "own_vram_mib", None))
        sampler.start()
        rows = C.load_prompts(cell["prompts"], n = cell.get("n"), ids = cell.get("ids"))
        steps = int(cell["steps"])
        try:
            # the OS file cache the load starts from (between arms, a cold vs warm page cache moves load_s by tens
            # of seconds: a 6 GiB prequant file pushed out by another home cost 22 s); options.page_cache "drop"
            # asks the kernel to drop the weight files' clean pages first, and the residency after is what counts
            rec["page_cache"] = C.page_cache_state(C.cell_weight_files(cell), drop = opts.get("page_cache") == "drop")
            pc = rec["page_cache"]
            say(f"page cache before load: {pc['method']} {pc.get('resident_frac')} of {pc['bytes'] / 2**30:.2f} GiB "
                f"in {pc['files']} file(s)" + (" (dropped first)" if pc.get("dropped") else "")
                + (f", read {pc['read_rate_mib_s']} MiB/s" if pc.get("read_rate_mib_s") else ""))
        except Exception as exc:  # noqa: BLE001 - a probe failure is recorded, never fatal
            rec["page_cache"] = {"method": "error", "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
        if opts.get("clear_verdict_caches"):
            rec["verdict_caches"] = _clear_verdict_caches(cell)
            say(f"verdict caches: {rec['verdict_caches']}")
        rec["gpu_before_load"] = C.gpu_query() or None  # matrix.pressure_void reads it when the load breaks
        t_load = time.time()
        rec["phase"] = "load"  # where a BROKEN cell stopped (matrix.pressure_void excuses load failures only)
        rec["status"] = backend.load() or {}
        backend.last_status = rec["status"]
        rec["load_s"] = round(time.time() - t_load, 2)
        rec["timing"]["load_s"] = rec["load_s"]
        rec["phase"] = "render"
        rec["host_after_load"] = C.host_memory()
        say(f"loaded in {rec['load_s']}s: {json.dumps(rec['status'], default = str)[:400]}")

        cadence = opts.get("cadence")
        gap_s = float(opts.get("gap_s") or 0) if cadence == "gapped" else 0.0
        if cadence == "back_to_back":
            backend.defer_media = True  # nothing between two requests: the media is read after the last render
        tap = getattr(backend, "lever_lines", None) if cadence else None
        chunks: list = []  # in-process Studio: its own log lines per render (timed_kernels.marked_log)
        seen = [0]  # from the first line: the load's own decisions (a race run at load or deferred) come first

        def lines_since() -> list:
            if not tap:
                return []
            cur = tap()
            new, seen[0] = cur[seen[0]:], len(cur)
            return new

        def one(kind: str, row: dict, n_steps: int) -> tuple:
            if gap_s and rec["requests"]:
                time.sleep(gap_s)  # gapped cadence: an idle spell before every render after the first
            before = lines_since()
            backend.begin_render()
            backend.reset_peak()
            t0 = time.time()
            result = backend.render(row, n_steps)
            backend.sync()
            t1 = time.time()
            if tap:
                chunks.append((before, lines_since()))
            if result.peak_alloc_gib is None and backend.in_process:
                result.peak_alloc_gib = backend.peak_alloc_gib()
            ev = sorted(backend.step_events, key = lambda e: e[2])
            stamps = [(s, t) for s, _, t in ev]
            step_med = C.polled_step_s(stamps)
            seen, deltas, prev = set(), [], None
            for s, _, t in ev:
                if s in seen:
                    continue
                seen.add(s)
                if prev is not None and s > prev[0]:
                    deltas.append(round((t - prev[1]) / (s - prev[0]), 5))
                prev = (s, t)
            win = sampler.window(t0, t1)
            req = {"kind": kind, "id": row.get("id"), "seed": row.get("seed"), "prompt_id": row.get("id"),
                   "total_s": round(t1 - t0, 4), "steps": n_steps, "step_s": deltas,
                   "step_s_polled": round(step_med, 5) if step_med is not None else None,
                   "first_step_s": round(ev[0][2] - t0, 4) if ev else None,
                   "phases": _phases(t0, t1, ev, backend.phase_events, step_med),
                   "peak_vram_over_base_gib": None if win["over_base_mib"] is None else round(win["over_base_mib"] / 1024, 3),
                   "peak_vram_own_gib": None if win["own_mib"] is None else round(win["own_mib"] / 1024, 3),
                   "peak_rss_tree_gib": None if win["rss_tree_mib"] is None else round(win["rss_tree_mib"] / 1024, 3),
                   "clocks": sampler.clocks(t0, t1), "t0": round(t0, 3), "t1": round(t1, 3)}
            if result.step_s is not None:
                req["step_s_reported"] = result.step_s
            req.update(backend.request_facts or {})
            if parity and kind == "new":
                req["parity"] = _parity_from(backend, dump, t0, t1)
            rec["requests"].append(req)
            return result, t1 - t0, req

        warm = {"id": "warmup", "prompt": WARMUP_PROMPT, "seed": WARMUP_SEED, "split": "warmup"}
        _, wall, req = one("cold", warm, steps)
        rec["cold_s"] = round(wall, 3)
        rec["timing"].update({"first_render_s": round(wall, 3), "cold_s": round(rec["load_s"] + wall, 3),
                              "first_step_s": req.get("first_step_s")})
        tw = time.time()
        for i in range(1, int(cell.get("warmup") or 1)):
            one("warmup", {**warm, "seed": WARMUP_SEED + i}, steps)
        rec["warmup_s"] = round(time.time() - tw, 2)
        if opts.get("concurrency"):
            _run_concurrent(cell, backend, sampler, rows, steps, out, rec, say, device)
            rows = []  # the concurrent requests are the timed set: no single-client new / short renders
        race = {}
        if cadence and hasattr(backend, "race_status"):
            race["before_timed"] = backend.race_status()
        t_timed = time.time()
        timed = [(row, *one("new", row, steps)) for row in rows]
        if cadence and hasattr(backend, "race_status"):
            race["after_timed"] = backend.race_status()
        if cadence:
            rec["cadence"] = {"mode": cadence, "gap_s": gap_s or None, "gaps_s": TK.gaps(rec["requests"]),
                              "pre_renders": 1 + max(0, int(cell.get("warmup") or 1) - 1), "timed_renders": len(rows)}
            rec["cadence"]["max_gap_s"] = max(rec["cadence"]["gaps_s"] or [0.0])
            rec["timed_kernels"] = _timed_kernels(backend, chunks, rec["cadence"]["pre_renders"], len(rows), steps,
                                                  race if any(race.values()) else None)
        for row, result, wall, req in timed:
            if getattr(result, "deferred", None) is not None:
                result = backend.fetch_deferred(result)
            entry = {**row, "wall_s": round(wall, 3), "step_s": result.step_s, "peak_alloc_gib": result.peak_alloc_gib,
                     **({"extra": result.extra} if result.extra else {})}
            if cell["kind"] == "video":
                entry.update(C.save_video(result.frames, out / row["id"], fps = result.fps or cell.get("fps") or 16,
                                          every = int(cell.get("save_frames_every") or 1)))
                media = {"id": row["id"], "file": entry["file"], "frames": entry.get("frames"),
                         "height": (entry.get("shape") or [None])[0], "width": (entry.get("shape") or [None, None])[1]}
            else:
                img = C.to_pil(result.image)
                C.save_image(img, out / f"{row['id']}.png")
                entry["file"] = f"{row['id']}.png"
                media = {"id": row["id"], "file": entry["file"], "width": img.size[0], "height": img.size[1],
                         "frames": None}
            rec["renders"].append(entry)
            rec["media"].append(media)
            say(f"{row['id']} {wall:.2f}s" + (f" step {req['step_s_polled']:.4f}s" if req.get("step_s_polled") else ""))
        if hasattr(backend, "drop_deferred"):
            backend.drop_deferred()  # the back-to-back warm-ups' gallery items
        short_steps = 0 if opts.get("concurrency") else int(cell.get("short_steps") or 0)
        if short_steps and short_steps < steps:
            for j, row in enumerate(rows[: int(cell.get("short_n") or 0)]):
                seed = int(row["seed"]) + SAME_SEED_STRIDE * (j + 1)
                rec["long"].append(round(one("same", {**row, "seed": seed}, steps)[1], 3))
                rec["short"].append(round(one("same", {**row, "seed": seed + 1}, short_steps)[1], 3))
        t_end = time.time()
        rec["status_after"] = backend.status() or {}
        backend.last_status = rec["status_after"] or rec["status"]
        comp, src = _compile_s(backend)
        rec["timing"]["compile_s"], rec["timing"]["compile_s_source"] = comp, src
        new_med = C.stat_median([r["total_s"] for r in rec["requests"] if r["kind"] == "new"])
        if new_med is not None:
            rec["timing"]["compile_s_derived"] = round(rec["timing"]["first_render_s"] - new_med, 3)
        if rec.get("throughput"):
            problems_c = _concurrent_problems(rec)
            if problems_c:
                rec.setdefault("concurrency_problems", problems_c)
        clocks = sampler.clocks(t_timed, t_end)
        if not clocks.get("samples"):  # a timed window shorter than the clock sampling period
            clocks = {**sampler.clocks(), "window": "whole cell"}
        rec["telemetry"].update({**clocks, "source": sampler.source})
        if rec.get("throughput") and (rec["throughput"].get("clocks") or {}).get("samples"):
            # the concurrent window IS the timed window: its clocks are the ones a pair is checked on
            rec["telemetry"].update({**rec["throughput"]["clocks"], "window": "concurrent"})
        _engagement(cell, backend, rec)
        contradictions = _settings(cell, backend, rec)
        if parity:
            new = [r for r in rec["requests"] if r["kind"] == "new"]
            ev = (new[0].get("parity") if new else None) or {}
            resolved = _sampler_from_hooks(backend.resolved_settings() or _resolved_from_cell(cell, steps), ev)
            rec["parity"] = {**ev, "resolved": resolved,
                             "precision": backend.precision() or {}, "output": rec["media"][0] if rec["media"] else None,
                             "bline": new[0].get("bline") if new else None,
                             # the PNG encoding the stack wrote (engines.png_facts + its pin): parity.check_png
                             "png": next(((r.get("extra") or {}).get("png") for r in rec["renders"]
                                          if (r.get("extra") or {}).get("png")), None)}
        problems = schema.engagement_problems(rec) + contradictions + list(rec.get("concurrency_problems") or [])
        if problems:
            rec["verdict"], rec["reason"] = "VOID", "; ".join(problems)
        else:
            rec["verdict"] = "ok"
        rec["phase"] = "done"
    except NotSupported as exc:  # the stack has no path for this model / mode: NOT_RUN with the reason
        rec.update({"verdict": "NOT_RUN", "reason": str(exc)[:500], "phase": rec.get("phase") or "load"})
        say(f"NOT_RUN: {exc}")
    except Exception as exc:  # noqa: BLE001 - a broken cell is a result, recorded as such
        rec["verdict"] = "BROKEN"
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:2000]}"
        rec["reason"] = rec["error"][:500]
        rec["traceback"] = traceback.format_exc()[-4000:]
        say(f"BROKEN {rec['error'][:300]}")
    finally:
        if sampler is not None:
            sampler.stop()
            w = sampler.window()
            gib = (lambda v: None if v is None else round(v / 1024, 3))  # noqa: E731
            rec["memory"].update({"peak_vram_device_gib": gib(w["device_mib"]),
                                  "peak_vram_over_base_gib": gib(w["over_base_mib"]),
                                  "peak_vram_own_gib": gib(w["own_mib"]), "peak_rss_tree_gib": gib(w["rss_tree_mib"]),
                                  "peak_rss_server_gib": gib(w["rss_server_mib"]),
                                  "baseline_vram_gib": gib(sampler.baseline_mib)})
            rec["telemetry"]["source"] = sampler.source
            vram_source(rec, sampler, backend)
            memory_scope(rec, cell, device)
            rec["telemetry"]["n_samples"] = w["n"]
            rec["telemetry"]["timeline"] = sampler.timeline(1.0)
            # v1 fields, kept for older readers (score.py, matrix.py)
            rec["peak_smi_gib"] = rec["memory"]["peak_vram_device_gib"] or 0.0
            rec["smi_baseline_gib"] = rec["memory"]["baseline_vram_gib"] or 0.0
            rec["peak_smi_delta_gib"] = rec["memory"]["peak_vram_over_base_gib"] or 0.0
            rec["peak_own_gib"] = rec["memory"]["peak_vram_own_gib"] or 0.0
        rec["host_end"] = C.host_memory()
        try:
            rec["env"] = C.env_fingerprint(backend.trees() if backend else None)
        except Exception as exc:  # noqa: BLE001
            rec["env"] = {"error": str(exc)}
        _revisions(rec, backend)
        _baseline_ui_provenance(rec, backend)
        pin_problem = _studio_pin(cell, rec)
        if pin_problem and rec.get("verdict") == "ok":
            rec["verdict"], rec["reason"] = "VOID", pin_problem
        C.finalize_record(rec)
        if rec["verdict"] == "ok":
            bad = schema.validate(rec)
            if bad:
                rec["verdict"], rec["reason"] = "VOID", "schema: " + "; ".join(bad)
        C.write_record(out, rec)
        if backend is not None:
            try:
                backend.close()
            except Exception as exc:  # noqa: BLE001
                say(f"close failed: {exc}")
        if ballast is not None:
            ballast.stop()
        _drop_fresh_cache(rec)  # a fresh cache is never reused and must not fill a small VM disk
    say(f"{rec['verdict']}: median {rec['timing'].get('new_s_median')}s/{'clip' if cell['kind'] == 'video' else 'image'}, "
        f"s/step polled {rec['timing'].get('step_s_polled_median')} derived {rec['timing'].get('step_s_derived')}, "
        f"peak own {rec['memory'].get('peak_vram_own_gib')} GiB -> {out / C.RECORD}")
    return rec


RACE_SIZES = (2, 4, 8)  # Studio's race refuses a size above 8 (diffusion_batch_race.MAX_RACE_SIZE)
RACE_DEFERRED_RE = re.compile(r"(?i)deferred")


def race_sizes(spec, n: int, cap) -> list:
    """The batch sizes to race: options.studio_race.sizes, or "auto" = each of 2 / 4 / 8 the window can form (at most
    N and the coalescing cap)."""
    want = spec.get("sizes", "auto") if isinstance(spec, dict) else "auto"
    if want == "auto":
        top = min(int(n), int(cap or 8))
        return [k for k in RACE_SIZES if k <= top]
    return sorted({int(k) for k in want})


def studio_race(cell: dict, backend, opts: dict, n: int, steps: int, say) -> dict:
    """options.studio_race: Studio's measured batching race on this load, run here, after the cold and warm-up renders
    and before the per-size warm-up and the window (never inside it). The request, Studio's report (a verdict per
    size: promoted, speedup bounds, path, quality_gate, serves), its request_batching after the race and the seconds it
    took go into throughput.studio_race. A load whose speed profile is still deferred (it engages on the third image)
    gets one more untimed warm-up render, up to 3 times. options.studio_g2c_inject (a labelled tier) then writes a PASS
    G2c verdict for each promoted size the quality gate held back (backend.inject_g2c), so the measured sizes serve.
    A 409 is Studio refusing the race on this load: recorded, the window runs as Studio then batches."""
    spec = opts.get("studio_race")
    spec = spec if isinstance(spec, dict) else {}
    fields = generate_fields_for_race(cell, opts, steps)
    cap = opts.get("studio_batch_max") or 8
    body = {"width": fields.get("width") or 1024, "height": fields.get("height") or 1024, "steps": int(steps),
            "guidance": fields.get("guidance"), "sizes": race_sizes(spec, n, cap),
            "repeats": int(spec.get("repeats", 3)), "accuracy": bool(spec.get("accuracy", True))}
    body = {k: v for k, v in body.items() if v is not None}
    out: dict = {"request": body, "attempts": [], "extra_warmups": 0}
    if not body["sizes"]:
        out["skipped"] = f"no race size fits N={n} / cap {cap}"
        return out
    t0 = time.time()
    res: dict = {}
    for attempt in range(4):
        res = backend.batch_race(body, timeout_s = float(spec.get("timeout_s", 3600)))
        out["attempts"].append({k: v for k, v in res.items() if k != "body"})
        if res.get("status") == 409 and RACE_DEFERRED_RE.search(str(res.get("detail"))) and attempt < 3:
            # the speed profile engages on the load's third image: one more untimed render, then race again
            backend.render({"id": f"race_warmup{attempt}", "prompt": f"{WARMUP_PROMPT}, race warm-up {attempt + 1}",
                            "seed": WARMUP_SEED + 901 + attempt, "split": "warmup"}, steps)
            out["extra_warmups"] += 1
            continue
        break
    out["s"] = round(time.time() - t0, 2)
    out["status"] = res.get("status")
    if res.get("status") == 200:
        b = res.get("body") or {}
        rep = b.get("race") or {}
        out["report"] = rep
        out["request_batching_after"] = b.get("request_batching")
        out["sizes"] = {str(k): {f: (v or {}).get(f) for f in ("promoted", "serves", "reason", "speedup_lb",
                                                               "speedup_median", "path", "arm", "quality_gate")}
                        for k, v in (rep.get("sizes") or {}).items() if isinstance(v, dict)}
        if opts.get("studio_g2c_inject") and hasattr(backend, "inject_g2c"):
            out["g2c_injected"] = backend.inject_g2c(rep)
            if out["g2c_injected"]:
                try:
                    out["request_batching_after_inject"] = C.request_batching(backend.status() or {})
                except Exception as exc:  # noqa: BLE001 - evidence only
                    out["request_batching_after_inject"] = {"error": str(exc)[:200]}
                if (out.get("request_batching_after_inject") or {}).get("mode") != "measured":
                    # the verdict file did not reach the server's lookup (another home, another key): a harness fault
                    out["inject_problem"] = (f"G2c verdicts written {out['g2c_injected']} but Studio's request_batching "
                                             f"is {out.get('request_batching_after_inject')}, not measured")
        promoted = sorted(int(k) for k, v in out["sizes"].items() if v.get("promoted"))
        say(f"studio race {body['sizes']} in {out['s']} s: promoted {promoted or 'none'}; request_batching "
            f"{(out.get('request_batching_after_inject') or out.get('request_batching_after') or {}).get('mode')}")
    elif res.get("status") == 409:
        out["refused"] = res.get("detail")
        say(f"studio race refused by Studio (409): {str(res.get('detail'))[:160]}")
    else:
        out["error"] = f"HTTP {res.get('status')}: {str(res.get('detail'))[:300]}"
        say(f"studio race failed: {out['error']}")
    return out


def generate_fields_for_race(cell: dict, opts: dict, steps: int) -> dict:
    """The width / height / guidance the timed requests send (studio_http.generate_fields), so the race measures the
    shape and guidance its verdicts are keyed by."""
    gen = dict(opts.get("generate") or {})
    return {"width": gen.get("width", cell.get("width")), "height": gen.get("height", cell.get("height")),
            "guidance": gen.get("guidance", cell.get("guidance"))}


def shared_start_max(reqs: list, tol_s: float = 0.1) -> tuple:
    """(largest group of ok requests sharing one server-side start, how): starts derived from the engine's own queue
    wait (vLLM-Omni metrics.stage_durations.queue_wait_ms) are grouped when within ``tol_s`` of the previous start (one
    batch dispatches its members together; serial renders are at least one render apart); other starts by 10 ms
    rounding, as before."""
    qw = sorted(r["t_start"] for r in reqs if r.get("ok") and r.get("t_start") is not None
                and "queue_wait" in str(r.get("t_start_source") or ""))
    best, how = 0, None
    if qw:
        run, prev = 0, None
        for t in qw:
            run = run + 1 if prev is not None and t - prev <= tol_s else 1
            prev = t
            best = max(best, run)
        how = f"requests whose engine-reported start (t_submit + queue_wait_ms) is within {tol_s:g} s of the previous"
    starts: dict = {}
    for r in reqs:
        if r.get("t_start") is not None and r.get("ok") and "queue_wait" not in str(r.get("t_start_source") or ""):
            starts[round(r["t_start"], 2)] = starts.get(round(r["t_start"], 2), 0) + 1
    if starts and max(starts.values()) > best:
        best, how = max(starts.values()), "requests sharing a server-side start"
    return best, how


def shared_start_groups(reqs: list, tol_s: float = 0.1) -> tuple:
    qw = sorted(r["t_start"] for r in reqs if r.get("ok") and r.get("t_start") is not None
                and "queue_wait" in str(r.get("t_start_source") or ""))
    if qw:
        groups, prev = [], None
        for t in qw:
            if prev is not None and t - prev <= tol_s:
                groups[-1] += 1
            else:
                groups.append(1)
            prev = t
        return groups, (f"inferred: requests whose engine-reported start (t_submit + queue_wait_ms) is within "
                        f"{tol_s:g} s of the previous")
    starts: dict = {}
    for r in reqs:
        if r.get("t_start") is not None and r.get("ok"):
            starts[round(r["t_start"], 2)] = starts.get(round(r["t_start"], 2), 0) + 1
    if starts:
        return list(starts.values()), "inferred: requests sharing a server-side start (10 ms)"
    return [], None


def _hist(sizes) -> dict:
    if isinstance(sizes, dict):
        items = [(int(k), int(v)) for k, v in sizes.items() if int(v)]
    else:
        items = [(s, list(sizes).count(s)) for s in set(sizes)]
    return {str(k): v for k, v in sorted(items)}


# batch_source texts derived from request start times: inferred evidence, never a stack's own statement
_TIMING_SOURCES = ("requests whose engine-reported start", "requests sharing a server-side start")


def _image_only_evidence(ev: dict, kind: str | None) -> bool:
    return kind == "video" and not ev.get("studio_call_sizes") and "images.batch" in str(ev.get("batch_source") or "")


def batch_histogram(evidence: dict, reqs: list, request_batch: int = 1, kind: str | None = None) -> dict:
    """Realized batch-size histogram from the strongest evidence; sizes None (UNAVAILABLE) rather than invented."""
    ev = evidence or {}
    ok = [r for r in reqs if r.get("ok")]
    n_ok = len(ok)
    out: dict = {"sizes": None, "source": None, "requests_ok": n_ok, "unit": "requests per engine call"}
    if int(request_batch or 1) > 1:
        out["images_per_request"] = int(request_batch)
    sizes = None
    if _image_only_evidence(ev, kind):
        out["source"] = "UNAVAILABLE: Studio reports no video batch count (its image batch log says nothing about clips)"
        return out
    if ev.get("studio_call_sizes"):
        sizes, out["source"] = _hist(ev["studio_call_sizes"]), "Studio status.batch_trace.call_sizes (window delta)"
    elif ev.get("batch_lines") and ev.get("batch_sizes"):
        sizes, out["source"] = _hist(ev["batch_sizes"]), f"server log: {ev.get('batch_source')}"
    else:
        fb = [int(r["fake_batch"]) for r in ok if r.get("fake_batch")]
        if fb:
            # each request carries its batch size: ceil(requests / s) calls of size s
            sizes = {str(s): -(-fb.count(s) // s) for s in sorted(set(fb))}
            out["source"] = "fake server per-request batch size"
        elif ev.get("batch_max") == 1 and ev.get("batch_source") and "attached" not in str(ev.get("batch_source")) \
                and not str(ev.get("batch_source")).startswith(_TIMING_SOURCES):
            # explicit statements only: a max of 1 from request start times falls through to the start groups below
            sizes = {"1": n_ok} if n_ok else {}
            out["source"] = f"stack statement: {ev['batch_source']}"
        else:
            groups, how = shared_start_groups(reqs)
            if groups:
                sizes, out["source"] = _hist(groups), how
    if sizes is None:
        out["source"] = ("UNAVAILABLE: " + str(ev.get("batch_source"))) if ev.get("batch_source") else \
            "UNAVAILABLE: the stack exposes no batch sizes for this window"
        return out
    out["sizes"] = sizes
    acc = sum(int(k) * v for k, v in sizes.items())
    out["requests_in_histogram"] = acc
    if acc < n_ok:
        # unlogged requests (SGLang logs only merged batches) are not counted as batch 1
        out["requests_unlogged"] = n_ok - acc
    return out


def batching_outcome(tp: dict, kind: str | None = None) -> dict:
    """{"batched", "max_batch", "reason"} for a window; the stack's own reason wins over the window problem."""
    ev = tp.get("batch_evidence") or {}
    hist = tp.get("batch_histogram") or {}
    hsizes = [int(k) for k, v in (hist.get("sizes") or {}).items() if v]
    authoritative = bool(hsizes) and not str(hist.get("source") or "").startswith(("inferred", "UNAVAILABLE"))
    bmax = None if _image_only_evidence(ev, kind) else tp.get("observed_batch_max")
    if authoritative:
        bmax = max(hsizes)  # reported call sizes outrank observed_batch_max
    elif bmax is None and hsizes:
        bmax = max(hsizes)
    batched = None if bmax is None else bool(bmax > 1)
    why = []
    if not batched:
        if tp.get("batching_note"):
            why.append(tp["batching_note"])
        rb = tp.get("request_batching") or {}
        for side in ("end", "start"):
            x = rb.get(side) or {}
            if x.get("mode") == "serial" and x.get("reason") and not any(str(x["reason"]) in w for w in why):
                why.append(f"Studio request_batching serial ({x['reason']})")
                break
        if not why and ev.get("batch_source") and not _image_only_evidence(ev, kind):
            why.append(str(ev["batch_source"]))
        why += [p for p in tp.get("window_problems") or [] if str(p).startswith("batching expected")]
        if bmax is None and not why:
            why.append("UNAVAILABLE: the stack exposes no batch evidence for this window")
    if tp.get("rejected"):
        why.append(f"{tp['rejected']} request(s) rejected by the server (409 / 429): never batched or served")
    return {"batched": batched, "max_batch": bmax, "reason": "; ".join(why) or None}


def _run_concurrent(cell: dict, backend, sampler, rows: list, steps: int, out: Path, rec: dict, say, device) -> None:
    """The concurrent window (concurrency.py): N clients, unique requests, per-request times, rec["throughput"]."""
    import concurrency as K  # noqa: PLC0415

    opts = cell.get("options") or {}
    n = int(opts["concurrency"])
    video = cell.get("kind") == "video"
    count = int(opts.get("requests") or (2 if video else 4) * n)
    # the whole prompt set (not just the first n), so variations start only once every prompt was sent
    rows = C.load_prompts(cell["prompts"], ids = cell.get("ids")) or rows
    reqs = K.request_rows(rows, count, unique = opts.get("concurrency_unique", True) is not False)
    tp_extra: dict = {}
    cool = opts.get("cool_to_c") or os.environ.get("DBENCH_START_TEMP_C")
    if cool and device is not None:
        tp_extra["cooldown"] = T.cooldown(device, float(cool), log = say)  # every level starts from the same card temp
    rounds = int(opts.get("concurrency_warmup_rounds", 1))
    expect_batch = bool(opts.get("expect_batching")) and n > 1
    serial_note = None
    if opts.get("studio_race") and n > 1 and hasattr(backend, "batch_race"):
        rec["phase"] = "studio_race"
        tp_extra["studio_race"] = studio_race(cell, backend, opts, n, steps, say)
    try:  # the load's own batching statement (Studio #19667: status.request_batching), read before the window
        st_pre = backend.status() or {}
    except Exception:  # noqa: BLE001
        st_pre = {}
    rb_start = C.request_batching(st_pre)
    tp_extra["request_batching_start"] = rb_start
    if expect_batch:
        # a load Studio declares serial (#19667 makes CUDA-graph loads serial by rule) is reported serial, not VOID,
        # and skips the per-size warm-up. Without the field (older heads) the tier is the fallback: a CUDA-graph load
        # never coalesces there either
        if rb_start is not None:
            if rb_start["mode"] == "serial":
                expect_batch = False
                serial_note = f"serial: Studio request_batching mode serial ({rb_start.get('reason') or 'no reason'})"
        else:
            t0_tier = C.resolved_tier(st_pre) if st_pre else None
            if t0_tier and t0_tier.get("cuda_graph"):
                expect_batch = False
                serial_note = ("serial: no coalescing on CUDA-graph loads (status: cuda_graph on; no request_batching "
                               "field in status)")
    st0 = getattr(backend, "last_status", None) or {}
    bmax = int(((st0.get("batching") or {}) if isinstance(st0, dict) else {}).get("max_batch")
               or opts.get("studio_batch_max") or opts.get("batch_max") or n)
    # warm-up waves (untimed, warm-up prompt variants, never in the timed set): a batching arm gets one wave of every
    # size 1..min(N, batch max) the window can form, so each batch shape compiles / autotunes here (SGLang's first
    # batch of 2 took 82 s on the B200 smoke); other arms get `rounds` waves of N. A compile line inside the window
    # still voids the cell (below)
    waves = (list(range(1, min(n, bmax) + 1)) if expect_batch and opts.get("concurrency_warmup", "sizes") == "sizes"
             else [n] * rounds if n > 1 else [])
    sized = {}
    if expect_batch and hasattr(backend, "warm_batch_sizes"):
        # a stack that coalesces only at batch sizes its load already compiled (Studio #19667 on a static-shape
        # compile): one request per size 2..min(N, cap) compiles each, before the coalescing waves
        rec["phase"] = "batch_size_warmup"
        sized = backend.warm_batch_sizes(list(range(2, min(n, bmax) + 1)), steps, WARMUP_PROMPT, WARMUP_SEED + 501)
        tp_extra["batch_size_warmup_s"] = sized
    if waves:
        rec["phase"] = "concurrent_warmup"
        tw0, went, i = time.time(), [], 0
        for k in waves:
            wrows = [{"id": f"warmup_c{i + j}", "prompt": f"{WARMUP_PROMPT}, variation {i + j + 1}",
                      "seed": WARMUP_SEED + 101 + i + j, "split": "warmup"} for j in range(k)]
            i += k
            wst: dict = {}
            went += K.run_clients(backend, wrows, steps, k, timeout_s = float(opts.get("concurrency_timeout_s", 4 * 3600)),
                                  status = wst)
            if wst.get("timed_out"):
                # warm-up requests still on the server (or never sent) would overlap and skew the measured window:
                # the cell is BROKEN, never a window started behind live workers
                tp_extra["warmup_timeout"] = wst
                raise RuntimeError(f"concurrent warm-up wave of {k} exceeded concurrency_timeout_s "
                                   f"({float(opts.get('concurrency_timeout_s', 4 * 3600)):.0f} s): {wst['live_workers']} "
                                   f"worker(s) still live, {wst['not_submitted']} request(s) not sent; no measured "
                                   "window is started behind them")
        for e in went:
            h = e["handle"]
            rec["requests"].append({"kind": "warmup", "id": e["row"]["id"], "seed": e["row"]["seed"], "client": e["client"],
                                    "concurrent": True, "ok": e["error"] is None, "error": e["error"],
                                    "total_s": round(h.t_done - h.t_submit, 4) if h and h.t_done else None})
        tp_extra["warmup"] = {"waves": waves, "requests": len(went), "s": round(time.time() - tw0, 3),
                              "failed": sum(1 for e in went if e["error"])}
        if cool and device is not None:
            tp_extra["cooldown_after_warmup"] = T.cooldown(device, float(cool), log = say)
    rec["phase"] = "concurrent"
    say(f"concurrent: {n} clients, {count} requests" + (f", open loop {opts['arrival']}" if opts.get("arrival") else ""))
    try:  # the batch counters right before the window (warm-up waves and the race already counted)
        st_win0 = backend.status() or {}
    except Exception:  # noqa: BLE001 - evidence only
        st_win0 = {}
    backend.reset_peak()
    mark0 = backend.log_mark()
    t_begin = time.time()
    entries = K.run_clients(backend, reqs, steps, n, arrival = opts.get("arrival"),
                            timeout_s = float(opts.get("concurrency_timeout_s", 4 * 3600)))
    t_end = time.time()
    mark1 = backend.log_mark()
    out_reqs = []
    for e in entries:
        h, row = e["handle"], e["row"]
        ev = sorted(h.step_events, key = lambda x: x[2]) if h is not None else []
        deltas, prev, seen = [], None, set()
        for st, _, t in ev:
            if st in seen:
                continue
            seen.add(st)
            if prev is not None and st > prev[0]:
                deltas.append(round((t - prev[1]) / (st - prev[0]), 5))
            prev = (st, t)
        # submit() raised before returning a handle: the client's own stamps (concurrency.run_clients)
        t_sub = h.t_submit if h is not None else e.get("t_submit")
        t_done = h.t_done if h is not None else e.get("t_failed")
        req = {"kind": "conc", "id": row.get("id"), "seed": row.get("seed"), "prompt_id": row.get("id"),
               "client": e.get("client"), "ok": e["error"] is None, "steps": steps, "step_s": deltas,
               "t_submit": None if t_sub is None else round(t_sub, 4),
               "t_start": None if h is None or h.t_start is None else round(h.t_start, 4),
               "t_done": None if t_done is None else round(t_done, 4),
               "total_s": round(t_done - t_sub, 4) if (t_sub and t_done and e["error"] is None) else None,
               "queue_wait_s": round(h.t_start - t_sub, 4) if (h is not None and h.t_start and t_sub) else None,
               "first_step_s": round(ev[0][2] - t_sub, 4) if (ev and t_sub) else None,
               "t0": None if t_sub is None else round(t_sub, 3), "t1": None if t_done is None else round(t_done, 3)}
        if row.get("variation_of"):
            req["variation_of"] = row["variation_of"]
        if e["error"]:
            req["error"] = e["error"]
            req["rejected"] = bool(e.get("rejected"))
        if h is not None:
            req.update(h.facts or {})
        rec["requests"].append(req)
        out_reqs.append(req)
        result = e["result"]
        if result is None:
            continue
        more = list(getattr(result, "more", None) or [])
        req["outputs"] = 1 + len(more)  # options.request_batch: one request, B images (throughput counts images)
        entry = {**{k: v for k, v in row.items() if k != "prompt"}, "prompt": row.get("prompt"),
                 "wall_s": req["total_s"], "step_s": result.step_s, "peak_alloc_gib": result.peak_alloc_gib,
                 **({"extra": result.extra} if result.extra else {})}
        if video:
            entry.update(C.save_video(result.frames, out / row["id"], fps = result.fps or cell.get("fps") or 16,
                                      every = int(cell.get("save_frames_every") or 1)))
            media = {"id": row["id"], "file": entry["file"], "frames": entry.get("frames"),
                     "height": (entry.get("shape") or [None])[0], "width": (entry.get("shape") or [None, None])[1]}
        else:
            img = C.to_pil(result.image)
            C.save_image(img, out / f"{row['id']}.png")
            entry["file"] = f"{row['id']}.png"
            media = {"id": row["id"], "file": entry["file"], "width": img.size[0], "height": img.size[1],
                     "frames": None}
            if more:
                # image 0 (the request's own seed) is <id>.png, paired by prompt id + seed with the B=1 run; the
                # rest of the batch is kept beside it, never in rec["media"] (no batch-1 twin to score against)
                entry["batch_files"] = []
                for i, extra_img in enumerate(more, start = 1):
                    C.save_image(C.to_pil(extra_img), out / f"{row['id']}__b{i}.png")
                    entry["batch_files"].append(f"{row['id']}__b{i}.png")
                seeds = (result.extra or {}).get("seeds")
                if seeds:
                    entry["batch_seeds"] = seeds
        rec["renders"].append(entry)
        rec["media"].append(media)
    tp = K.throughput(out_reqs, n, kind = cell.get("kind", "image"), open_loop = bool(opts.get("arrival")))
    rb = int(opts.get("request_batch") or 1)
    if rb > 1:
        tp["request_batch"] = rb
        short = [r.get("id") for r in out_reqs if r.get("ok") and int(r.get("outputs") or 1) != rb]
        if short:
            tp.setdefault("problems_request_batch", short[:8])
    win = sampler.window(t_begin, t_end)
    gib = (lambda v: None if v is None else round(v / 1024, 3))  # noqa: E731
    st = getattr(backend, "last_status", None) or {}
    tp.update({"t_begin": round(t_begin, 3), "t_end": round(t_end, 3), "wall_s": round(t_end - t_begin, 3),
               "arrival": opts.get("arrival"), "unique_requests": opts.get("concurrency_unique", True) is not False,
               "peak_vram_device_gib": gib(win["device_mib"]), "peak_vram_over_base_gib": gib(win["over_base_mib"]),
               "peak_vram_own_gib": gib(win["own_mib"]), "clocks": sampler.clocks(t_begin, t_end),
               "batching": st.get("batching") if isinstance(st, dict) else None,
               "coalescing": st.get("coalescing") if isinstance(st, dict) else None, **tp_extra})
    # did batching happen: the server's own log lines in the window, else shared server-side starts
    wf = backend.window_facts(backend.log_between(mark0, mark1), steps) or {}
    batches = [r.get("fake_batch") for r in out_reqs if r.get("fake_batch")]
    if batches:
        wf.update({"batch_max": max(batches), "batch_source": "fake server batch sizes"})
    shared, shared_how = shared_start_max(out_reqs)
    if shared:
        wf["shared_start_max"] = shared
        if wf.get("batch_max") is None:
            wf.update({"batch_max": shared, "batch_source": shared_how})
    tp["batch_evidence"] = {k: v for k, v in wf.items() if k != "problems"}
    tp["observed_batch_max"] = wf.get("batch_max")
    tp["expect_batching"] = expect_batch
    if serial_note:
        tp["batching_note"] = serial_note
        if (wf.get("batch_max") or 0) > 1:
            tp["batching_note"] += f"; yet the window shows batch {wf.get('batch_max')}"
    tp["window_problems"] = list(wf.get("problems") or [])
    if tp.get("problems_request_batch"):
        tp["window_problems"].append(f"request_batch {rb}: requests that returned another image count "
                                     f"{tp.pop('problems_request_batch')}")
    if wf.get("compile_lines"):
        tp["window_problems"].append(f"compile / autotune inside the timed window ({len(wf['compile_lines'])} line(s), "
                                     f"first: {wf['compile_lines'][0][:120]})")
    try:  # the load's tier as of the window's end (CUDA graphs are captured on the first renders, after load)
        st_now = backend.status() or st
    except Exception:  # noqa: BLE001 - evidence only
        st_now = st
    tier = C.resolved_tier(st_now) if isinstance(st_now, dict) and st_now else None
    if tier:
        tp["batch_evidence"]["load_tier"] = {k: tier.get(k) for k in ("speed_mode", "compiled", "cuda_graph")}
    bt0 = st_win0.get("batch_trace") if isinstance(st_win0, dict) else None
    bt1 = st_now.get("batch_trace") if isinstance(st_now, dict) else None
    if isinstance(bt0, dict) or isinstance(bt1, dict):
        # Studio's own count of the batched calls by size (#19837 batch_trace.call_sizes), window delta
        c0 = (bt0 or {}).get("call_sizes") or {}
        c1 = (bt1 or {}).get("call_sizes") or {}
        delta = {k: int(c1.get(k) or 0) - int(c0.get(k) or 0) for k in sorted(set(c0) | set(c1), key = str)
                 if int(c1.get(k) or 0) - int(c0.get(k) or 0)}
        tp["batch_evidence"]["studio_call_sizes"] = delta
        tp["batch_evidence"]["studio_call_sizes_note"] = ("Studio status.batch_trace.call_sizes, end minus start of "
                                                          "the window (warm-ups and the race happen before it)")
    sr = tp_extra.get("studio_race")
    if isinstance(sr, dict) and sr.get("error"):
        # a race that never ran (route missing, server error) is a setup failure of a race arm, not Studio's verdict
        tp["window_problems"].append(f"studio race did not run: {sr['error']}")
    if isinstance(sr, dict) and sr.get("inject_problem"):
        tp["window_problems"].append(f"studio forced tier not engaged: {sr['inject_problem']}")
    rb_end = C.request_batching(st_now) if isinstance(st_now, dict) else None
    tp["request_batching"] = {"start": tp_extra.get("request_batching_start"), "end": rb_end,
                              "source": "Studio status.request_batching" if (rb_end or tp_extra.get(
                                  "request_batching_start")) else "not reported by this stack / head"}
    if expect_batch and rb_end is not None and rb_end["mode"] == "serial":
        # the load turned serial during the window (graphs captured on its first renders): Studio's word, not a VOID
        expect_batch = False
        tp["expect_batching"] = False
        tp["batching_note"] = f"serial: Studio request_batching mode serial at window end ({rb_end.get('reason')})"
    if expect_batch and (wf.get("batch_max") or 0) <= 1:
        why = ""
        if tier and tier.get("cuda_graph"):
            why = "; the load uses CUDA graphs, which never coalesce in Studio #19667"
        tp["window_problems"].append(f"batching expected but the largest observed batch is {wf.get('batch_max')} "
                                     f"({wf.get('batch_source') or 'no evidence'}{why}): a serial run, not a batching "
                                     "result")
    pp = (st.get("pipeline_proof") if isinstance(st, dict) else None) or None
    if pp and not pp.get("found"):
        tp["window_problems"].append(f"no log proof of the expected pipeline ({pp.get('expect')})")
    tp["batch_histogram"] = batch_histogram(tp["batch_evidence"], out_reqs, rb, kind = cell.get("kind"))
    tp["batching_outcome"] = batching_outcome(tp, kind = cell.get("kind"))
    tp["queue_wait_n"] = sum(1 for r in out_reqs if r.get("ok") and r.get("queue_wait_s") is not None)
    rec["throughput"] = tp
    rec["timing"]["latency_p50_s"] = tp["latency_s"]["p50"]
    say(f"concurrent: {tp['completed']}/{tp['requests']} ok, {tp.get('per_min')} {tp['unit']}/min, p50 "
        f"{tp['latency_s']['p50']} s p95 {tp['latency_s']['p95']} s")


def cooldown_problems(tp: dict) -> list:
    """A requested pre-window temperature gate (the level's start cooldown, the one after the concurrent warm-up) that
    timed out or could not read the card: the window started from an unproven temperature and feeds no comparison."""
    out = []
    for key, what in (("cooldown", "start-of-level cooldown"), ("cooldown_after_warmup", "post-warm-up cooldown")):
        g = tp.get(key) or {}
        if g.get("gate") == "timeout":
            out.append(f"concurrent: {what} timed out ({g.get('temp_c')} C > {g.get('target_c')} C)")
        elif g.get("gate") == "unavailable":
            out.append(f"concurrent: {what} could not read the card temperature (unavailable)")
    return out


def _concurrent_problems(rec: dict) -> list:
    """What voids a concurrent window: failed requests, a duplicated (prompt, seed) when uniqueness was asked for,
    a request served from the baseline UI's cache."""
    tp = rec.get("throughput") or {}
    reqs = [r for r in rec.get("requests") or [] if r.get("kind") == "conc"]
    out: list = []
    out += list(tp.get("window_problems") or [])
    if tp.get("completed") == 0:
        out.append(f"concurrent: no request served ({tp.get('rejected')} rejected)")
    if tp.get("failed"):
        errs = sorted({str(r.get("error"))[:120] for r in reqs if not r.get("ok") and not r.get("rejected")})
        out.append(f"concurrent: {tp['failed']} of {tp['requests']} requests failed ({'; '.join(errs[:3])})")
    out += cooldown_problems(tp)
    if tp.get("unique_requests"):
        keys = [(r.get("id"), r.get("seed")) for r in reqs]
        if len(set(keys)) != len(keys):
            out.append("concurrent: a request id / seed was sent twice")
    return out


def _sampler_from_hooks(resolved: dict, ev: dict) -> dict:
    """A server stack whose client sees no scheduler class (Studio over HTTP) leaves sampler / scheduler unstated;
    the class the parity hook saw set the sigmas inside that server names them instead. A stated value is kept."""
    cls = ev.get("sigma_source") if ev.get("source") == "hooks" else None
    if not cls or (resolved.get("sampler") is not None and resolved.get("scheduler") is not None):
        return resolved
    from backends.studio_inproc import scheduler_names  # noqa: PLC0415

    sampler, sched, name = scheduler_names(str(cls))
    out = dict(resolved)
    for key, val in (("sampler", sampler), ("scheduler", sched)):
        if out.get(key) is None and val is not None:
            out[key] = val
            out[f"{key}_source"] = f"server scheduler class {name} (parity hook)"
    return out


def _resolved_from_cell(cell: dict, steps: int) -> dict:
    o = cell.get("options") or {}
    return {"steps": steps, "cfg": o.get("cfg", cell.get("guidance")), "sampler": o.get("sampler"),
            "scheduler": o.get("scheduler"), "shift": o.get("shift", o.get("flow_shift")), "width": cell.get("width"),
            "height": cell.get("height"), "frames": cell.get("frames"), "source": "cell (not read back from the stack)"}


def _studio_pin(cell: dict, rec: dict) -> str | None:
    """A Studio arm that names the commit it must run (options.expect_studio_sha, the rented VM's UNSLOTH_SHA) is
    VOID when the Studio that ran reports another (or none): the pair would time an unpinned Studio."""
    want = str((cell.get("options") or {}).get("expect_studio_sha") or "")
    if not want or cell.get("backend") not in ("studio", "studio_http"):
        return None
    got = str((rec.get("revisions") or {}).get("studio") or "")
    if len(got) >= 7 and (want.startswith(got) or got.startswith(want)):
        return None
    return f"Studio ran {got or 'an unreported revision'!s}, the VM pinned {want[:12]}"


def _revisions(rec: dict, backend) -> None:
    r = rec["revisions"]
    env = rec.get("env") or {}
    pk = env.get("packages") or {}
    st = rec.get("status") or {}
    facts = (st.get("facts") or {}) if isinstance(st, dict) else {}
    trees = env.get("trees") or {}
    r["studio"] = r.get("studio") or st.get("studio_rev") or trees.get("studio")
    # the git commit zoo was installed from (vm_setup pins it with UNSLOTH_ZOO_REF), else the bare version
    r["zoo"] = r.get("zoo") or (env.get("package_commits") or {}).get("unsloth_zoo") or pk.get("unsloth_zoo")
    r["blineui_sha"] = r.get("blineui_sha") or st.get("bline_commit") or trees.get("blineui")
    r["blineui_tag"] = r.get("blineui_tag") or st.get("bline_tag") or facts.get("blineui_version")
    r["custom_nodes"] = r.get("custom_nodes") or st.get("custom_nodes")
    r["torch"] = r.get("torch") or facts.get("torch") or pk.get("torch")
    r["cuda"] = r.get("cuda") or env.get("torch_cuda")
    r["triton"] = r.get("triton") or C._version("triton")


def _baseline_ui_provenance(rec: dict, backend) -> None:
    """After the timed work, for baseline-UI: record package and memory-mode provenance; sends nothing to the server."""
    if backend is None or rec.get("backend") != "blineui":
        return
    for key, fn in (("baseline_packages", "package_provenance"), ("memory_mode", "memory_mode")):
        f = getattr(backend, fn, None)
        if f is None:
            continue
        try:
            val = f()
        except Exception as exc:  # noqa: BLE001 - provenance only, never the verdict
            val = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
        if key == "baseline_packages":
            val = val or {}
            rec["revisions"]["bline_kitchen"] = val.get("bline-kitchen") or {"error": val.get("error") or "not found"}
            rec["revisions"]["bline_aimdo"] = val.get("bline-aimdo") or {"error": val.get("error") or "not found"}
        else:
            rec.setdefault("memory", {})["memory_mode"] = val


def main() -> int:
    ap = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", help = "cell JSON (merged over the built-in defaults)")
    ap.add_argument("--spec", help = "spec file; with --tag picks one of its cells")
    ap.add_argument("--tag")
    ap.add_argument("--set", action = "append", default = [], metavar = "KEY=JSON",
                    help = "override a cell field, e.g. --set n=2 --set options.speed_mode='\"off\"'")
    ap.add_argument("--parity", action = "store_true", help = "parity probe: one render with sigma / pass / noise hooks")
    ap.add_argument("--out", required = True)
    args = ap.parse_args()
    if args.spec:
        spec = C.load_spec(args.spec)
        cells = {c["tag"]: c for c in spec["cells"]}
        if args.tag not in cells:
            ap.error(f"--tag must be one of {sorted(cells)}")
        cell = C.merge_cell(spec["defaults"], cells[args.tag])
    elif args.cell:
        cell = C.merge_cell({}, json.loads(args.cell))
    else:
        ap.error("--cell or --spec/--tag is required")
    for item in args.set:
        key, _, raw = item.partition("=")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        target = cell
        *path, leaf = key.split(".")
        for part in path:
            target = target.setdefault(part, {})
        target[leaf] = value
    mem_block = B.maybe_reexec_scoped(B.spec(cell), [sys.executable, *sys.argv])
    rec = run(cell, Path(args.out), parity = args.parity, mem_block = mem_block)
    return 0 if rec["verdict"] == "ok" else (4 if rec["verdict"] == "NOT_RUN" else 3)


if __name__ == "__main__":
    raise SystemExit(main())
