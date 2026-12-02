#!/usr/bin/env python3
"""Criteria G412: the ROCm MoE LDS fitter now models gfx950 / gfx1250 async copy. On gfx1151 (64 KiB, register-staged)
nothing may change.

  head_is_worse  any head case fails (pick error, launcher error, rel L2 >= 1e-2 vs fp64, non-finite, a compiled
                 kernel over the card's LDS), the head picks differ from the base picks, or the head pytest of the
                 ROCm MoE tests is not green.

Gates: both states ran every case on gfx1151 ROCm and imported their own checkout; the head ran pytest.
"""
from __future__ import annotations

TITLE = "G412: ROCm MoE fallback LDS fitter, gfx1151 no-regression (base main vs head main + arch-aware fit)"
MODE = "regression"
NEEDS = ["rocm", "gpu"]


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        cs = o.get("cases") or {}
        out.append((f"{name} ran cases", bool(cs), str(o.get("env"))[:300]))
        for tag, r in cs.items():
            env = r.get("env") or {}
            out.append((f"{name} {tag} on gfx1151 ROCm", "gfx1151" in str(env.get("arch")) and bool(env.get("hip")),
                        str(env)[:200] or str(r.get("log_tail"))[-300:]))
            out.append((f"{name} {tag} imported its own checkout",
                        str(env.get("unsloth", "")).startswith(str(o.get("checkout"))), str(env.get("unsloth"))))
    head = obs.get("head") or {}
    out.append(("head ran pytest", "rc" in (head.get("pytest") or {}), str(head.get("pytest"))[:200]))
    return out


def _case_ok(r):
    if r.get("phase") != "done" or not r.get("ok"):
        return False
    lds = (r.get("env") or {}).get("max_shared_mem") or 65536
    return all(v["shared"] <= lds for vals in (r.get("compiled_shared") or {}).values() for v in vals if "shared" in v)


def _picks(r):
    return [(c.get("BLOCK_SIZE_M"), c.get("BLOCK_SIZE_N"), c.get("BLOCK_SIZE_K"), c.get("num_warps"),
             c.get("num_stages")) for c in r.get("picked") or []]


def table(obs):
    rows = ["| state | case | phase | ok | picked (M,N,K,w,s) | lds model | compiled shared | rel L2 | error |",
            "|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for tag, r in ((obs.get(name) or {}).get("cases") or {}).items():
            shared = {k: sorted({v.get("shared") for v in vals if "shared" in v})
                      for k, vals in (r.get("compiled_shared") or {}).items() if vals}
            g = {gn: {k: round(v[k].get("rel_l2", -1), 5) for k in ("fwd", "dX", "dW") if k in v}
                 for gn, v in (r.get("gemms") or {}).items()}
            err = (r.get("pick_error") or r.get("error") or "")[:200]
            rows.append(f"| {name} | {tag} | {r.get('phase')} | {r.get('ok')} | {_picks(r)} | {r.get('lds_model')} | "
                        f"{shared} | {g} | {err} |")
    for name in ("base", "head"):
        p = (obs.get(name) or {}).get("pytest")
        if p:
            rows.append(f"\n{name} pytest rc {p.get('rc')}: {str(p.get('log_tail'))[-1200:]}")
    return "\n".join(rows)


def head_is_worse(base, head):
    bc, hc = (base or {}).get("cases") or {}, (head or {}).get("cases") or {}
    bad = [t for t, r in hc.items() if not _case_ok(r)]
    if bad:
        return True, f"head cases failed: {bad}"
    diff = [t for t in hc if t in bc and _picks(hc[t]) != _picks(bc[t])]
    if diff:
        return True, f"gfx1151 picks changed: {[(t, _picks(bc[t]), _picks(hc[t])) for t in diff]}"
    rc = ((head or {}).get("pytest") or {}).get("rc")
    if rc != 0:
        return True, f"head pytest rc {rc}"
    return False, f"all {len(hc)} head cases fit and match fp64, picks identical to base, head pytest green"
