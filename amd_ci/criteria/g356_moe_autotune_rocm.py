#!/usr/bin/env python3
"""Criteria G356: unsloth MoE kernel auto-tuning crashes with an illegal memory access on gfx1151 at small dims.

  base_shows_defect  the small-dims (E16 H512 I256) auto-tuning raises (illegal memory access) at the base
  head_is_fixed      every repro that ran at the head tuned without an exception and its picked configs match fp64
                     (fwd / dX / dW rel L2 < 1e-2, finite), including the real dims (no regression)

Gates: both states ran on gfx1151 ROCm and imported their own checkout; every repro wrote its JSON.
"""
from __future__ import annotations

TITLE = "G356: unsloth MoE grouped GEMM auto-tuning illegal memory access on gfx1151 (small dims)"
MODE = "differential"
NEEDS = ["rocm", "gpu", "nvidia", "windows"]

SMALL = ("small_k4", "small_k4_r2", "small_k8")


def _repro(o):
    return (o or {}).get("repro") or {}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        rp = _repro(o)
        out.append((f"{name} ran repros", bool(rp), str(o.get("env"))[:300]))
        for tag, r in rp.items():
            env = r.get("env") or {}
            out.append((f"{name} {tag} on gfx1151 ROCm", "gfx1151" in str(env.get("arch")) and bool(env.get("hip")),
                        str(env)[:200] or str(r.get("log_tail"))[-300:]))
            out.append((f"{name} {tag} imported its own checkout",
                        str(env.get("unsloth", "")).startswith(str(o.get("checkout"))), str(env.get("unsloth"))))
    return out


def _fmt_sweep(sw):
    rows = []
    for tag, s in (sw or {}).items():
        by = {}
        for r in s.get("rows") or []:
            st = r["status"]
            if st == "exception":
                st = "OOR" if r.get("exc") == "OutOfResources" else "exc"
            by.setdefault(r["kernel"], {}).setdefault(st, []).append(r)
        for k, st in by.items():
            counts = {a: len(b) for a, b in st.items()}
            stages = {}
            for a in ("crash", "exc", "bad"):
                for r in st.get(a, []):
                    stages[r["cfg"]["num_stages"]] = stages.get(r["cfg"]["num_stages"], 0) + 1
            rows.append(f"{tag} {k}: {counts} failing by num_stages {stages} env {s.get('env')}")
            for r in (st.get("crash", []) + st.get("exc", []) + st.get("bad", []))[:40]:
                rows.append(f"  {r['status']} {r['cfg']} {r.get('data', '')} {str(r.get('msg') or r.get('rel_l2') or r.get('rc'))[:80]}")
    return rows


def table(obs):
    rows = ["| state | repro | tune_ok | phase | check | error |", "|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for tag, r in _repro(obs.get(name)).items():
            chk = {k: round(v.get("rel_l2", -1), 5) for k, v in (r.get("check") or {}).items()}
            rows.append(f"| {name} | {tag} | {r.get('tune_ok')} | {r.get('phase')} | {chk} | "
                        f"{str(r.get('error') or '')[:160]} |")
    for name in ("base", "head"):
        for tag, r in _repro(obs.get(name)).items():
            rows.append(f"{name} {tag} picked: {r.get('picked')}")
            rows.append(f"{name} {tag} benchmarked counts: "
                        f"{ {k: len(v) for k, v in (r.get('benchmarked') or {}).items()} }")
        rows += _fmt_sweep((obs.get(name) or {}).get("stress"))
        for tag, dt in ((obs.get(name) or {}).get("dwtime") or {}).items():
            for case, rec in (dt.get("cases") or {}).items():
                rows.append(f"{name} dW time {tag} {case}: " + ", ".join(
                    f"{k} median {v.get('median_ms')} ms {v.get('ms')} rel_l2 {v.get('rel_l2')} {v.get('error', '')}"
                    for k, v in rec.items()))
            if dt.get("error"):
                rows.append(f"{name} dW time {tag} error: {str(dt.get('error'))[:200]}")
    p = (obs.get("head") or {}).get("pytest")
    if p:
        rows.append(f"head pytest rc {p.get('rc')}: {str(p.get('log_tail'))[-600:]}")
    return "\n".join(rows)


def base_shows_defect(base):
    rp = _repro(base)
    return any(rp.get(t, {}).get("tune_ok") is False for t in SMALL)


def head_is_fixed(head):
    rp = _repro(head)
    if not all(t in rp for t in SMALL):
        return False
    for tag, r in rp.items():
        if tag.endswith("_optin"):
            continue
        if r.get("tune_ok") is False or r.get("phase") != "done" or not r.get("check_ok"):
            return False
    if (head.get("pytest") or {}).get("rc") != 0:
        return False
    stress = head.get("stress") or {}
    if not stress:
        return False
    for s in stress.values():
        rows = [r for r in s.get("rows") or [] if r["status"] != "started"]
        if not any(r["status"] == "ok" for r in rows):
            return False
        for r in rows:
            if r["status"] in ("crash", "bad") or (r["status"] == "exception" and r.get("exc") != "OutOfResources"):
                return False
    return True
