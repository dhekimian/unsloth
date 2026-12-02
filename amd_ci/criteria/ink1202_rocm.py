#!/usr/bin/env python3
"""Criteria: unsloth#20518 ROCm (HIP gfx1151 bundle): is the pin-set head slower than the prebuilt the older
unsloth-rocm:studio image named (b12651-mix-c7059d6)?

Context: the unsloth-rocm:studio image runs llama.cpp from the Linux VULKAN bundle (docker/Dockerfile.studio-rocm,
UNSLOTH_LLAMA_CPP_BACKEND=vulkan), so the user's 70 -> 50 / 28 -> 13 tok/s is judged by criteria/ink1202_vulkan.py.
This leg asks the separate question the pin set must answer for HIP users: does b12858-mix, or the head, run
these scaled-expert MoE models slower on ROCm than b12651-mix did?

States: base = b12651-mix-c7059d6 release (ROCm gfx1151 bundle); head = upstream b12927 + 47-pin set (99294e2116)
built in this run with the host ROCm; b12858_rel = b12858-mix-86f7dbf release; base_src = the b12858-mix tree
built in this run like the head. Toolchain factor per model f = base_src / b12858_rel (same tree, different
toolchain); head is compared as head / f, so a toolchain difference cannot read as a regression or a fix.

REGRESSION = for any model: device model buffer < 90% of base, more CPU MUL_MAT_ID nodes than base, pp512 or
tg128 (toolchain-adjusted) below (1 - tol) x base with tol = max(7%, 2 x repeat spread), or test-backend-ops
MUL_MAT_ID FAILs on ROCm0. The b12858 release vs b12651 ratio is reported (does the user's drop reproduce on HIP).
"""

from __future__ import annotations

TITLE = "unsloth#20518 ROCm (Linux gfx1151 HIP bundle): b12651-mix (base) vs pin set b12927+99294e2116 (head)"
MODE = "regression"
# rocm / gpu are torch-derived (no torch here); the gates prove ROCm0 = gfx1151 ran every state.
NEEDS = ["linux", "discrete_gpu"]
_OBS: dict = {}


def _states(obs):
    return {n: s for n, s in obs.items() if not n.startswith("_") and isinstance(s, dict)}


def _pm(s, m):
    return ((s or {}).get("per_model") or {}).get(m) or {}


def _sc(s, m):
    return _pm(s, m).get("sched") or {}


def _mib(s, m):
    dev = (s or {}).get("dev") or "ROCm0"
    return sum(v for k, v in ((_sc(s, m).get("bufs_mib")) or {}).items() if k.startswith(dev))


def _med(s, m, kind):
    want = (512, 0) if kind == "pp" else (0, 128)
    for r in ((_pm(s, m).get("bench") or {}).get("rows") or []):
        if (r.get("n_prompt"), r.get("n_gen")) == want:
            return r.get("median_ts"), (r.get("rel_spread") or 0.0)
    return None, 0.0


def _models(s):
    return list(((s or {}).get("per_model") or {}).keys())


def _factor(m, kind):
    r, _ = _med(_OBS.get("b12858_rel"), m, kind)
    s, _ = _med(_OBS.get("base_src"), m, kind)
    return (s / r) if (r and s) else None


def gates(obs):
    _OBS.clear()
    _OBS.update(obs)
    st = _states(obs)
    out = [
        ("every state ran on ROCm0 = the gfx1151 Radeon",
         bool(st) and all(any(d.startswith("ROCm0") and ("gfx1151" in d or "Radeon" in d)
                              for d in (s.get("devices") or [])) for s in st.values()),
         "; ".join(f"{n}: {(s.get('devices') or s.get('notes'))}" for n, s in st.items())[:900]),
        ("every planned probe finished in every state",
         all(s.get("_probe_rc") == 0 and set(s.get("probes_planned") or []) <= set(s.get("probes_done") or [])
             for s in st.values()),
         "; ".join(f"{n}: missing {sorted(set(s.get('probes_planned') or []) - set(s.get('probes_done') or []))} "
                   f"notes {s.get('notes')}" for n, s in st.items())[:1500]),
        ("the base loaded every model on ROCm0 (> 10 GiB device model buffer)",
         bool(_models(obs.get("base"))) and all(_mib(obs.get("base"), m) > 10240 for m in _models(obs.get("base"))),
         ", ".join(f"{m} {_mib(obs.get('base'), m):.0f}" for m in _models(obs.get("base")))),
    ]
    fs = {f"{m} {k}": _factor(m, k) for m in _models(obs.get("base")) for k in ("pp", "tg")}
    out.append(("toolchain factor base_src / b12858_rel measured and within 25% for every model and test",
                bool(fs) and all(f is not None and abs(f - 1) <= 0.25 for f in fs.values()),
                ", ".join(f"{k} {v:.3f}" if v else f"{k} -" for k, v in fs.items())))
    sp = {f"{n} {m} {k}": _med(obs.get(n), m, k)[1] for n in ("base", "head") for m in _models(obs.get(n)) for k in ("pp", "tg")}
    out.append(("repeat spread of base and head <= 15% on every pp512 / tg128 (tolerances scale with it)",
                bool(sp) and all(v <= 0.15 for v in sp.values()), ", ".join(f"{k} {v:.1%}" for k, v in sp.items())[:900]))
    return out


def _fmt(x):
    return f"{x:.1f}" if isinstance(x, (int, float)) else "-"


def table(obs):
    rows = ["| state | model | ROCm0 MiB | CPU MUL_MAT_ID | CPU nodes/graph | splits | CPU ops (top) | pp512 med (spread) | tg128 med (spread) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for n, s in _states(obs).items():
        for m in _models(s):
            sc = _sc(s, m)
            pp, pps = _med(s, m, "pp")
            tg, tgs = _med(s, m, "tg")
            rows.append(f"| {n} | {m} | {_mib(s, m):.0f} | {(sc.get('cpu_ops') or {}).get('MUL_MAT_ID', 0)} | "
                        f"{sc.get('cpu_nodes_per_graph_max')} | {sc.get('max_splits')} | "
                        f"{dict(list((sc.get('cpu_ops') or {}).items())[:5])} | {_fmt(pp)} ({pps:.1%}) | {_fmt(tg)} ({tgs:.1%}) |")
    rows += ["", "| state | release / source | test-backend-ops MUL_MAT_ID (all) | scaled cases |", "|---|---|---|---|"]
    for n, s in _states(obs).items():
        t = s.get("tbo") or {}
        rows.append(f"| {n} | {s.get('release') or s.get('src')} | {t.get('all', '-')} | {t.get('scaled', '-')} |")
    return "\n".join(rows)


def head_is_worse(base, head):
    worse, notes = [], []
    rel = _OBS.get("b12858_rel") or {}
    for m in _models(base):
        if _mib(head, m) < 0.9 * _mib(base, m):
            worse.append(f"{m}: ROCm0 MiB {_mib(head, m):.0f} < 90% of base {_mib(base, m):.0f}")
        hm = (_sc(head, m).get("cpu_ops") or {}).get("MUL_MAT_ID", 0)
        bm = (_sc(base, m).get("cpu_ops") or {}).get("MUL_MAT_ID", 0)
        if hm > bm:
            worse.append(f"{m}: CPU MUL_MAT_ID {hm} > base {bm}")
        for kind in ("pp", "tg"):
            b, bs = _med(base, m, kind)
            h, hs = _med(head, m, kind)
            r, rs = _med(rel, m, kind)
            f = _factor(m, kind) or 1.0
            tol = max(0.07, 2 * max(bs, hs))
            if not (b and h):
                worse.append(f"{m} {kind}: missing (base {b}, head {h})")
                continue
            adj = h / f
            if adj < (1 - tol) * b:
                worse.append(f"{m} {kind}: head {h:.1f} (toolchain-adjusted {adj:.1f}) < {(1 - tol):.2f} x base {b:.1f}")
            notes.append(f"{m} {kind}: b12651 {b:.1f}, b12858 rel {_fmt(r)} ({(r / b - 1):+.0%} vs b12651)"
                         if r else f"{m} {kind}: b12651 {b:.1f}, b12858 rel -")
            notes[-1] += f", head {h:.1f} (adj {adj:.1f}, {(adj / b - 1):+.0%})"
    t = head.get("tbo") or {}
    if (t.get("all") or {}).get("fail", 0) or not (t.get("all") or {}).get("ok"):
        worse.append(f"test-backend-ops MUL_MAT_ID on ROCm0: {t.get('all')} {t.get('fail_lines', [])[:3]}")
    detail = "; ".join(notes)
    return bool(worse), (("; ".join(worse) + " || ") if worse else "") + detail
