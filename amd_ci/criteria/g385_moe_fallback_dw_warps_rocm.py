#!/usr/bin/env python3
"""Criteria G385: on gfx1151 the MoE fallback (_get_default_configs) and UNSLOTH_MOE_DISABLE_AUTOTUNE (heuristic) dW
configs run at num_warps 8, where the same tile is >= 5% faster at 4 warps (the autotuner's pick).

  base_shows_defect  the base picks 8 dW warps and, at real dims (E128 H2048 I768), the base's own fallback dW tiles are
                     >= 5% faster at 4 warps than at 8 (median of interleaved rounds), with the A/A spread (w8a vs w8b)
                     under 5%, and both warps match fp64 (rel L2 < 1e-2)
  head_is_fixed      the head picks 4 dW warps for both fallbacks, every small / real case picks, runs and matches
                     fp64, compiled LDS fits, and the head pytest passes

Gates: both states ran on gfx1151 ROCm, imported their own checkout, and finished the sweep.
"""
from __future__ import annotations

import statistics

TITLE = "G385: MoE fallback / disable-autotune dW num_warps on gfx1151 (8 -> 4)"
MODE = "differential"
NEEDS = ["rocm", "gpu", "nvidia", "windows"]

SMALL = ("disable_small", "default_small", "disable_small_k8")
REAL = "128,2048,768,8"
GAIN = 0.95


def _all(o):
    o = o or {}
    return {**(o.get("cases") or {}), **(o.get("timed") or {})}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        cs = _all(o)
        out.append((f"{name} ran cases", bool(cs), str(o.get("env"))[:300]))
        sw = o.get("sweep") or {}
        out.append((f"{name} sweep done", sw.get("phase") == "done" and bool(sw.get("runs")),
                    str(sw.get("error") or sw.get("log_tail"))[-300:]))
        for tag, r in {**cs, "sweep": sw}.items():
            env = r.get("env") or {}
            out.append((f"{name} {tag} on gfx1151 ROCm", "gfx1151" in str(env.get("arch")) and bool(env.get("hip")),
                        str(env)[:200] or str(r.get("log_tail"))[-300:]))
            out.append((f"{name} {tag} imported its own checkout",
                        str(env.get("unsloth", "")).startswith(str(o.get("checkout"))), str(env.get("unsloth"))))
    return out


def _med(v):
    return statistics.median(v) if v else None


def _stats(rec):
    ms = rec.get("ms") or {}
    w8, w4 = ms.get("w8a", []) + ms.get("w8b", []), ms.get("w4a", []) + ms.get("w4b", [])
    if not w8 or not w4:
        return None
    m8, m4 = _med(w8), _med(w4)
    aa = abs(_med(ms["w8a"]) - _med(ms["w8b"])) / m8
    return {"w8": m8, "w4": m4, "ratio": m4 / m8, "aa": aa}


def _exact(rec):
    return all(rec.get(f"finite_w{w}") and rec.get(f"rel_l2_w{w}", 1) < 1e-2 for w in (4, 8))


def _case_ok(r):
    if r.get("phase") != "done" or not r.get("ok"):
        return False
    lds = (r.get("env") or {}).get("max_shared_mem") or 65536
    for vals in (r.get("compiled_shared") or {}).values():
        for v in vals:
            if "shared" in v and v["shared"] > lds:
                return False
    return True


def table(obs):
    rows = ["| state | shape | gemm | source | kind | tile (M,N,K,s) | picked w | w8 ms | w4 ms | w4/w8 | A/A | rel L2 w8 / w4 | "
            "max abs w4-w8 | error |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for rec in ((obs.get(name) or {}).get("sweep") or {}).get("runs") or []:
            t = rec.get("tile") or {}
            st = _stats(rec) or {}
            f = lambda x, d = 2: "-" if x is None else round(x, d)  # noqa: E731
            rows.append(f"| {name} | {rec.get('shape')} | {rec.get('gemm')} | {rec.get('source')} | {rec.get('kind')} | "
                        f"{(t.get('BLOCK_SIZE_M'), t.get('BLOCK_SIZE_N'), t.get('BLOCK_SIZE_K'), t.get('num_stages'))} | "
                        f"{rec.get('picked_warps')} | {f(st.get('w8'))} | {f(st.get('w4'))} | {f(st.get('ratio'), 3)} | "
                        f"{f(st.get('aa'), 3)} | {f(rec.get('rel_l2_w8'), 6)} / {f(rec.get('rel_l2_w4'), 6)} | "
                        f"{rec.get('max_abs_w4_vs_w8')} | {(rec.get('error') or '')[:80]} |")
    rows += ["", "| state | case | ok | picked (M,N,K,w,s) | median ms gate_up / down (fwd, dX, dW) | error |",
             "|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for tag, r in _all(obs.get(name)).items():
            picked = [(c.get("BLOCK_SIZE_M"), c.get("BLOCK_SIZE_N"), c.get("BLOCK_SIZE_K"), c.get("num_warps"),
                       c.get("num_stages")) for c in r.get("picked") or []]
            g = {gn: tuple(v.get(k, {}).get("median_ms") and round(v[k]["median_ms"], 2) for k in ("fwd", "dX", "dW"))
                 for gn, v in (r.get("gemms") or {}).items()}
            err = (r.get("pick_error") or r.get("error") or "")[:160]
            rows.append(f"| {name} | {tag} | {r.get('ok')} | {picked} | {g} | {err} |")
    rows += ["", "| state | replay | rc | phase | per step: spec, max rel L2, first bad launch, inputs intact, error |",
             "|---|---|---|---|---|"]
    for name in ("base", "head"):
        for tag, r in ((obs.get(name) or {}).get("replay") or {}).items():
            steps = [(s.get("spec"), s.get("max_rel_l2") and round(s["max_rel_l2"], 5), s.get("bad"),
                      all((s.get("inputs_intact") or {"x": False}).values()), (s.get("error") or "")[:80])
                     for s in r.get("steps") or []]
            rows.append(f"| {name} | {tag} | {r.get('rc')} | {r.get('phase')} | {steps} |")
    p = (obs.get("head") or {}).get("pytest")
    if p:
        rows.append(f"\nhead pytest rc {p.get('rc')}: {str(p.get('log_tail'))[-800:]}")
    return "\n".join(rows)


def _real_dw(o):
    return [r for r in ((o or {}).get("sweep") or {}).get("runs") or []
            if r.get("shape") == REAL and r.get("kind") == "dW"]


def base_shows_defect(base):
    recs = _real_dw(base)
    if len(recs) < 4:
        return False
    for r in recs:
        st = _stats(r)
        if r.get("error") or not _exact(r) or st is None or st["aa"] >= 0.05:
            return False
        if r.get("picked_warps") != 8 or st["ratio"] > GAIN:
            return False
    return True


def head_is_fixed(head):
    cs = _all(head)
    if not all(t in cs for t in SMALL) or not (head or {}).get("timed"):
        return False
    if not all(_case_ok(r) for r in cs.values()):
        return False
    if any((r.get("picked") or [{}])[-1].get("num_warps") != 4 for r in cs.values()):
        return False
    recs = _real_dw(head)
    if len(recs) < 4 or any(r.get("picked_warps") != 4 or not _exact(r) for r in recs):
        return False
    return ((head or {}).get("pytest") or {}).get("rc") == 0
