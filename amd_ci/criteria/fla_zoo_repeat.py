#!/usr/bin/env python3
"""Criteria: a zoo test file run N times per state (fresh process each), base vs head flake rate, gfx1151 ROCm.

Regression mode. Head is WORSE when any head repeat has a failing / erroring test, or head passes fewer repeats
than base. Gates: ROCm gfx1151 venv, own unsloth_zoo import, every repeat ran (rc 0/1) at least one test that was
not skipped, at every state.
"""
from __future__ import annotations

import json

TITLE = "zoo conv frozen-filter test, repeated runs, base vs head, gfx1151"
MODE = "regression"
NEEDS = ["rocm", "gpu", "nvidia"]


def _reps(o):
    return (o or {}).get("repeats") or []


def _bad(p):
    return sorted(set(p.get("failed") or []) | set(p.get("errors") or []))


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        env = ((o.get("venv") or {}).get("env") or {})
        out.append((f"{name} venv sees a ROCm gfx1151 GPU", bool(env.get("cuda_available")) and bool(env.get("hip"))
                    and str(env.get("arch") or "").startswith("gfx1151"), json.dumps(env)[:300]))
        f = str(((o.get("zoo_import") or {}).get("file")) or "")
        out.append((f"{name} imported its own unsloth_zoo", bool(f) and f.startswith(str(o.get("checkout"))), f))
        reps = _reps(o)
        ok = [r.get("rc") in (0, 1) and (r.get("n_passed") or 0) + (r.get("n_failed") or 0) > 0 for r in reps]
        out.append((f"{name} every repeat ran tests", bool(reps) and all(ok),
                    f"{len(reps)} repeats; rc={[r.get('rc') for r in reps]} skipped={[r.get('n_skipped') for r in reps]}"))
    return out


def head_is_worse(base, head):
    hb = [_bad(r) for r in _reps(head)]
    bb = [_bad(r) for r in _reps(base)]
    hp, bp = sum(not x for x in hb), sum(not x for x in bb)
    worse = any(hb) or hp < bp
    return worse, f"head clean repeats {hp}/{len(hb)}, base {bp}/{len(bb)}; head failures: {[x for x in hb if x]}"


def table(obs):
    rows = ["| state | repeat | rc | passed | failed | skipped | failing tests |", "|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for i, r in enumerate(_reps(obs.get(name))):
            rows.append(f"| {name} | {i} | {r.get('rc')} | {r.get('n_passed')} | {r.get('n_failed')} | {r.get('n_skipped')} "
                        f"| {', '.join(_bad(r)) or 'none'} |")
    return "\n".join(rows)
