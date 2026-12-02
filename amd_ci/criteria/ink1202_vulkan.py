#!/usr/bin/env python3
"""Criteria: unsloth#20518 Vulkan, MoE experts with weight scales fall back to the CPU (b12818+ bases), gfx1151.

Root cause (known): ggml-org #28898 (b12818) moved per-expert weight scales into MUL_MAT(_ID) src; Vulkan
supports_op refused them until ggml-org #29791 (b12881). Every model here carries `ffn_*_exps.scale` tensors:
Inkling-2-Mini (gate_up + down, 20 layers), gemma-4-26B-A4B (down, 30 layers).

States (lib/ink1202_states.py): base = b12858-mix-86f7dbf release as shipped; head = upstream b12927 + the
47-pin candidate set (99294e2116), built in this run with the release's flags; base_src = upstream b12858 + the
shipped b12858-mix pins (71bd331ded) built the same way (toolchain A/A against base); ref_b12776 =
b12776-mix-ef2df21 (last good Vulkan prebuilt); prev_b12651 (Linux only) = b12651-mix-c7059d6, the llama.cpp the
older unsloth-rocm:studio image shipped (its Studio llama.cpp is the Linux Vulkan bundle, not ROCm).

Defect (per model) = any MUL_MAT_ID node scheduled on the CPU in the ~560-token prefill, or the device model
buffer (load_tensors, never system_info) below 90% of ref_b12776's. base_shows_defect: on the reported model
(Inkling-2-Mini UD-Q3_K_XL). head_is_fixed, for EVERY model: no defect; CPU nodes/graph and graph splits at most
ref + 2 (the b12776-mix level); pp512 and tg128 medians >= (1 - tol) x ref and, where the base was slower than
that, above the base by more than the noise; tol = max(10%, 2 x the larger repeat spread); test-backend-ops
MUL_MAT_ID on the device has 0 FAIL. Extra states: base_src must show the defect (control), the references must
be clean. The toolchain A/A (base vs base_src) is a gate: a toolchain that moves the numbers by itself makes the
comparison INCONCLUSIVE, never CONFIRMED.
"""

from __future__ import annotations

import os

_OS = "Windows" if os.name == "nt" else "Linux"
TITLE = (f"unsloth#20518 Vulkan ({_OS} gfx1151): b12858-mix (base) vs pin set b12927+99294e2116 (head); "
         "expert weights with .scale on the GPU")
MODE = "differential"
# No torch in this job: torch-derived gpu / exclusive_gpu would read False and render false gaps. The gates prove
# the Radeon device ran every state; the workflow holds the GPU concurrency group.
NEEDS = ["windows", "discrete_gpu"] if os.name == "nt" else ["linux", "vulkan", "amdvlk", "discrete_gpu"]
REPORTED = "ink_q3"
REF = "ref_b12776"
_OBS: dict = {}


def _states(obs):
    return {n: s for n, s in obs.items() if not n.startswith("_") and isinstance(s, dict)}


def _pm(s, m):
    return ((s or {}).get("per_model") or {}).get(m) or {}


def _mib(s, m):
    dev = (s or {}).get("dev") or "Vulkan0"
    return sum(v for k, v in (((_pm(s, m).get("sched") or {}).get("bufs_mib")) or {}).items() if k.startswith(dev))


def _sc(s, m):
    return _pm(s, m).get("sched") or {}


def _row(s, m, n_prompt, n_gen):
    for r in ((_pm(s, m).get("bench") or {}).get("rows") or []):
        if r.get("n_prompt") == n_prompt and r.get("n_gen") == n_gen:
            return r
    return {}


def _med(s, m, kind):
    r = _row(s, m, 512, 0) if kind == "pp" else _row(s, m, 0, 128)
    return r.get("median_ts"), (r.get("rel_spread") or 0.0)


def _models(s):
    return list(((s or {}).get("per_model") or {}).keys())


def _defect(s, m):
    sc = _sc(s, m)
    mmid = (sc.get("cpu_ops") or {}).get("MUL_MAT_ID", 0)
    ref_mib = _mib(_OBS.get(REF), m)
    small = bool(ref_mib) and _mib(s, m) < 0.9 * ref_mib
    bad = (not sc) or mmid > 0 or small
    return bad, f"{m}: CPU MUL_MAT_ID {mmid}, dev MiB {_mib(s, m):.0f} (ref {ref_mib:.0f})"


def _tol(*spreads):
    return max(0.10, 2 * max([x or 0.0 for x in spreads] or [0.0]))


def gates(obs):
    _OBS.clear()
    _OBS.update(obs)
    st = _states(obs)
    ref = obs.get(REF) or {}
    base, bsrc = obs.get("base") or {}, obs.get("base_src") or {}
    out = [
        ("every state ran on a Radeon device (the dev the probe used is listed and is AMD)",
         bool(st) and all(any(d.startswith(s.get("dev") or "Vulkan0") and ("Radeon" in d or "AMD" in d)
                              for d in (s.get("devices") or [])) for s in st.values()),
         "; ".join(f"{n}: {(s.get('devices') or s.get('notes'))}" for n, s in st.items())[:900]),
        ("every planned probe finished in every state",
         all(s.get("_probe_rc") == 0 and set(s.get("probes_planned") or []) <= set(s.get("probes_done") or [])
             for s in st.values()),
         "; ".join(f"{n}: missing {sorted(set(s.get('probes_planned') or []) - set(s.get('probes_done') or []))} "
                   f"notes {s.get('notes')}" for n, s in st.items())[:1500]),
        ("every model download matched its LFS sha256",
         all(all(v.get("ok") for v in (s.get("models") or {}).values()) and s.get("models") for s in st.values()),
         "; ".join(f"{n}: {[(k, v.get('ok')) for k, v in (s.get('models') or {}).items()]}" for n, s in st.items())[:600]),
        ("the reference build loaded Inkling-2-Mini on the GPU (> 10 GiB device model buffer)",
         _mib(ref, REPORTED) > 10240, f"{_mib(ref, REPORTED):.0f} MiB"),
        ("head and base_src are source builds whose backend library differs from each other and from the release",
         len({((obs.get(n) or {}).get("backend_lib") or {}).get("sha") for n in ("base", "head", "base_src")} - {None}) == 3,
         ", ".join(f"{n}={((obs.get(n) or {}).get('backend_lib') or {}).get('sha')}" for n in ("base", "head", "base_src"))),
    ]
    # Toolchain A/A: base_src is the shipped tree built by this run, so it must look like the release.
    ok, ev = True, []
    for m in _models(base):
        b_mmid = (_sc(base, m).get("cpu_ops") or {}).get("MUL_MAT_ID", 0)
        s_mmid = (_sc(bsrc, m).get("cpu_ops") or {}).get("MUL_MAT_ID", 0)
        bm, sm = _mib(base, m), _mib(bsrc, m)
        same_place = (b_mmid > 0) == (s_mmid > 0) and bm and abs(sm - bm) <= 0.01 * bm
        tb, sb = _med(base, m, "tg")
        ts, ss = _med(bsrc, m, "tg")
        tol = max(0.15, 2 * max(sb, ss))
        same_speed = bool(tb and ts) and abs(ts / tb - 1) <= tol
        ok = ok and bool(same_place) and same_speed
        ev.append(f"{m}: MiB {bm:.0f}/{sm:.0f}, CPU MMID {b_mmid}/{s_mmid}, tg {tb}/{ts} (tol {tol:.0%})")
    out.append(("toolchain A/A: base_src (b12858-mix tree built here) places and runs like the shipped release",
                ok and bool(_models(base)), "; ".join(ev)[:1200]))
    # Tolerances scale with the repeat spread; a noisy GPU-path measurement would make them lenient, so cap it.
    sp = {f"{n} {m} {k}": _med(obs.get(n), m, k)[1] for n in ("head", REF) for m in _models(obs.get(n)) for k in ("pp", "tg")}
    out.append(("repeat spread of the GPU-path arms (head, ref) <= 15% on every pp512 / tg128",
                bool(sp) and all(v <= 0.15 for v in sp.values()),
                ", ".join(f"{k} {v:.1%}" for k, v in sp.items())[:900]))
    return out


def _fmt(x):
    return f"{x:.1f}" if isinstance(x, (int, float)) else "-"


def table(obs):
    rows = ["| state | model | dev MiB | CPU MUL_MAT_ID | CPU nodes/graph | splits | CPU ops (top) | pp512 med (spread) | tg128 med (spread) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for n, s in _states(obs).items():
        for m in _models(s):
            sc = _sc(s, m)
            ops = dict(list((sc.get("cpu_ops") or {}).items())[:5])
            pp, pps = _med(s, m, "pp")
            tg, tgs = _med(s, m, "tg")
            rows.append(f"| {n} | {m} | {_mib(s, m):.0f} | {(sc.get('cpu_ops') or {}).get('MUL_MAT_ID', 0)} | "
                        f"{sc.get('cpu_nodes_per_graph_max')} | {sc.get('max_splits')} | {ops} | "
                        f"{_fmt(pp)} ({pps:.1%}) | {_fmt(tg)} ({tgs:.1%}) |")
    rows += ["", "| state | release / source | backend lib sha | test-backend-ops MUL_MAT_ID (all) | scaled cases | device |",
             "|---|---|---|---|---|---|"]
    for n, s in _states(obs).items():
        t = s.get("tbo") or {}
        rows.append(f"| {n} | {s.get('release') or s.get('src')} | {(s.get('backend_lib') or {}).get('sha')} | "
                    f"{t.get('all', '-')} | {t.get('scaled', '-')} | {(s.get('devices') or ['-'])[0][:80]} |")
    return "\n".join(rows)


def base_shows_defect(base):
    bad, why = _defect(base, REPORTED)
    others = "; ".join(_defect(base, m)[1] for m in _models(base) if m != REPORTED)
    return bad, f"{why}; {others}"


def head_is_fixed(head):
    base, ref = _OBS.get("base") or {}, _OBS.get(REF) or {}
    fails, notes = [], []
    for m in _models(head):
        bad, why = _defect(head, m)
        if bad:
            fails.append(why)
        hs, rs = _sc(head, m), _sc(ref, m)
        if (hs.get("cpu_nodes_per_graph_max") or 0) > (rs.get("cpu_nodes_per_graph_max") or 0) + 2 or \
                (hs.get("max_splits") or 0) > (rs.get("max_splits") or 0) + 2:
            fails.append(f"{m}: CPU nodes/graph {hs.get('cpu_nodes_per_graph_max')} splits {hs.get('max_splits')} "
                         f"vs ref {rs.get('cpu_nodes_per_graph_max')}/{rs.get('max_splits')}")
        for kind in ("pp", "tg"):
            h, hsp = _med(head, m, kind)
            r, rsp = _med(ref, m, kind)
            b, bsp = _med(base, m, kind)
            tol = _tol(hsp, rsp, bsp)
            if not (h and r and b):
                fails.append(f"{m} {kind}: missing (head {h}, ref {r}, base {b})")
                continue
            if h < (1 - tol) * r:
                fails.append(f"{m} {kind}: head {h:.1f} < {(1 - tol):.2f} x ref {r:.1f}")
            if b < (1 - tol) * r and h <= b * (1 + tol):
                fails.append(f"{m} {kind}: head {h:.1f} not above base {b:.1f} by > {tol:.0%}")
            notes.append(f"{m} {kind} {b:.1f}->{h:.1f} (ref {r:.1f})")
    t = head.get("tbo") or {}
    if (t.get("all") or {}).get("fail", 0) or not (t.get("all") or {}).get("ok"):
        fails.append(f"test-backend-ops MUL_MAT_ID: {t.get('all')} {t.get('fail_lines', [])[:3]}")
    if not (t.get("scaled") or {}).get("ok"):
        fails.append(f"test-backend-ops: no scaled (scale_gran>0) MUL_MAT_ID case ran OK on the device: {t.get('scaled')}")
    return (not fails), ("; ".join(fails) if fails else "; ".join(notes))


def state_is_fixed(name, obs):
    if name == "base_src":
        bad, why = _defect(obs, REPORTED)
        return bad, f"control (shipped tree rebuilt here), defect expected: {why}"
    if name in (REF, "prev_b12651"):
        res = [_defect(obs, m) for m in _models(obs)]
        clean = bool(res) and not any(b for b, _ in res)
        return clean, "reference, clean expected: " + "; ".join(w for _, w in res)
    return None
