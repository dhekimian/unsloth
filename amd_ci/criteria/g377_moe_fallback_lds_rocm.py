#!/usr/bin/env python3
"""Criteria G377: on gfx1151 the MoE fallback (_get_default_configs) and UNSLOTH_MOE_DISABLE_AUTOTUNE (heuristic) configs
overflow the 64 KiB LDS, because _fit_configs_to_smem skipped ROCm.

  base_shows_defect  a small-dims disable / default case raises (OutOfResources) at the base
  head_is_fixed      every case at the head picks, runs and matches fp64 (fwd / dX / dW at gate_up and down, rel L2
                     < 1e-2, finite), every compiled kernel's metadata.shared fits the card's LDS, the timed real-dims
                     runs (disable, default, tuned) all complete, and the head pytest passes

Gates: both states ran on gfx1151 ROCm and imported their own checkout.
"""
from __future__ import annotations

TITLE = "G377: MoE grouped GEMM fallback / disable-autotune configs overflow gfx1151 LDS (ROCm LDS fit)"
MODE = "differential"
NEEDS = ["rocm", "gpu", "nvidia", "windows"]

SMALL = ("disable_small", "default_small", "disable_small_k8")


def _all(o):
    o = o or {}
    return {**(o.get("cases") or {}), **(o.get("timed") or {})}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        cs = _all(o)
        out.append((f"{name} ran cases", bool(cs), str(o.get("env"))[:300]))
        for tag, r in cs.items():
            env = r.get("env") or {}
            out.append((f"{name} {tag} on gfx1151 ROCm", "gfx1151" in str(env.get("arch")) and bool(env.get("hip")),
                        str(env)[:200] or str(r.get("log_tail"))[-300:]))
            out.append((f"{name} {tag} imported its own checkout",
                        str(env.get("unsloth", "")).startswith(str(o.get("checkout"))), str(env.get("unsloth"))))
    return out


def _case_ok(r):
    if r.get("phase") != "done" or not r.get("ok"):
        return False
    lds = (r.get("env") or {}).get("max_shared_mem") or 65536
    for vals in (r.get("compiled_shared") or {}).values():
        for v in vals:
            if "shared" in v and v["shared"] > lds:
                return False
    return True


def _failed(r):
    return r.get("phase") != "done" or not r.get("ok") or bool(r.get("pick_error") or r.get("error"))


def table(obs):
    rows = ["| state | case | phase | ok | picked (M,N,K,w,s) | estimate | compiled shared | rel L2 / median ms | error |",
            "|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for tag, r in _all(obs.get(name)).items():
            picked = [(c.get("BLOCK_SIZE_M"), c.get("BLOCK_SIZE_N"), c.get("BLOCK_SIZE_K"), c.get("num_warps"),
                       c.get("num_stages")) for c in r.get("picked") or []]
            shared = {k: sorted({v.get("shared") for v in vals if "shared" in v})
                      for k, vals in (r.get("compiled_shared") or {}).items() if vals}
            g = {gn: {k: (round(v[k].get("rel_l2", -1), 5), v[k].get("median_ms"), (v[k].get("error") or "")[:60])
                      for k in ("fwd", "dX", "dW") if k in v} for gn, v in (r.get("gemms") or {}).items()}
            err = (r.get("pick_error") or r.get("error") or "")[:200]
            rows.append(f"| {name} | {tag} | {r.get('phase')} | {r.get('ok')} | {picked} | {r.get('estimate')} | "
                        f"{shared} | {g} | {err} |")
    p = (obs.get("head") or {}).get("pytest")
    if p:
        rows.append(f"\nhead pytest rc {p.get('rc')}: {str(p.get('log_tail'))[-800:]}")
    return "\n".join(rows)


def base_shows_defect(base):
    cs = (base or {}).get("cases") or {}
    return any(_failed(cs.get(t, {})) and ("OutOfResources" in str(cs.get(t, {}).get("pick_error"))
                                          or "OutOfResources" in str(cs.get(t, {}).get("gemms"))
                                          or "shared memory" in str(cs.get(t, {}).get("gemms")).lower())
               for t in SMALL)


def head_is_fixed(head):
    cs = _all(head)
    if not all(t in cs for t in SMALL) or not (head or {}).get("timed"):
        return False
    if not all(_case_ok(r) for r in cs.values()):
        return False
    return ((head or {}).get("pytest") or {}).get("rc") == 0
