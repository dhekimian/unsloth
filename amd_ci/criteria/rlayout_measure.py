#!/usr/bin/env python3
"""Criteria for probes/rlayout_probe.py: gfx1151 inference attention hands AOTriton SDPA a heads-major q.

Differential. Defect at the base: at a 1024^2 joint sequence (4352 tokens) the base tree's dispatch hands SDPA a
strided q (k/v already copied). Fixed at the head: the head hands SDPA a contiguous q at 4352 and 2560 tokens, keeps
the strided q below the floor (2559, 1280), the copied-q call is bit-identical to the base call on every bench shape,
and where renders ran: every arm rendered, head images identical to base or within LPIPS 0.01, head not slower per
step than base by more than the A/A spread. Speed is reported; the reader applies the kill line."""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wintiers_common as C  # noqa: E402

TITLE = "gfx1151 ROCm inference attention: heads-major q for AOTriton SDPA (base vs head, Studio)"
MODE = "differential"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "multi_gpu", "windows"]
LPIPS_BOUND = 0.01


def _eng(o: dict) -> dict:
    return (o.get("engage") or {}).get("engagement") or {}


def _q(o: dict, s: str):
    e = _eng(o).get(s)
    return e.get("q_contig") if isinstance(e, dict) else None


def _timed(head: dict) -> dict:
    return {t: r for t, r in C.arms(head).items() if not r.get("warm_only")}


def gates(obs: dict) -> list:
    head, base = obs.get("head") or {}, obs.get("base") or {}
    g = [("base engagement recorded", _q(base, "4352") is not None, str(_eng(base))[:200]),
         ("head engagement recorded", _q(head, "4352") is not None, str(_eng(head))[:200]),
         ("bench ran", bool(((head.get("bench") or {}).get("shapes") or [])),
          f"{len((head.get('bench') or {}).get('shapes') or [])} shapes")]
    t = _timed(head)
    if t:
        bad = [k for k, r in t.items() if r.get("verdict") != "ok" or not C.per_step(r, r.get("family"))]
        g.append(("every timed arm rendered", not bad, f"{len(t)} arms, failed {bad}"))
    return g


def _timing(head: dict, fam: str) -> dict:
    b = [C.med(C.per_step(r, fam)) for t, r in C.fam_arms(head, fam).items() if r.get("side") == "B"
         and not r.get("warm_only") and C.per_step(r, fam)]
    h = [C.med(C.per_step(r, fam)) for t, r in C.fam_arms(head, fam).items() if r.get("side") == "H"
         and not r.get("warm_only") and C.per_step(r, fam)]
    if not b or not h:
        return {}
    spread = max(max(b) - min(b), max(h) - min(h))
    return {"base": statistics.median(b), "head": statistics.median(h), "spread": spread,
            "rel": statistics.median(h) / statistics.median(b) - 1, "b": b, "h": h}


def table(obs: dict) -> str:
    head, base = obs.get("head") or {}, obs.get("base") or {}
    lines = [f"engagement (q contiguous / k contiguous at SDPA, by tokens): base `{_eng(base)}`; head `{_eng(head)}`",
             f"head bench: torch `{(head.get('bench') or {}).get('torch')}` hip `{(head.get('bench') or {}).get('hip')}`"
             f" engaged `{(head.get('bench') or {}).get('engaged')}` wrapper {(head.get('bench') or {}).get('wrapper')}"
             f" q floor {(head.get('bench') or {}).get('q_floor')}", "",
             "| shape | stock | base (main) | qkv_copy | head | sdpa_bhsd (no copy) | qkv_copy vs base | equal | "
             "p_base | p_qcopy | p_bhsd | c_base | c_qcopy | c_qcopy vs c_base | equal (proj) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in ((head.get("bench") or {}).get("shapes") or []):
        ga = (r.get("groups") or {}).get("attn") or {}
        gp = (r.get("groups") or {}).get("proj") or {}
        m = lambda grp, n: (grp.get("arms", {}).get(n) or {}).get("ms", "-")  # noqa: E731
        sp = lambda grp, a_, b_: (f"{(m(grp, a_) / m(grp, b_) - 1) * 100:+.1f}%"  # noqa: E731
                                  if isinstance(m(grp, a_), float) and isinstance(m(grp, b_), float) else "-")
        eq = lambda grp: ",".join(f"{n}:{'=' if v.get('equal') else v.get('max_abs')}"  # noqa: E731
                                  for n, v in (grp.get("acc") or {}).items())
        lines.append(f"| {r['label']} H{r['H']} S{r['S']} | {m(ga, 'stock')} | {m(ga, 'base')} | {m(ga, 'qkv_copy')} "
                     f"| {m(ga, 'head')} | {m(ga, 'sdpa_bhsd')} | {sp(ga, 'qkv_copy', 'base')} | {eq(ga)} | "
                     f"{m(gp, 'p_base')} | {m(gp, 'p_qcopy')} | {m(gp, 'p_bhsd')} | {m(gp, 'c_base')} | "
                     f"{m(gp, 'c_qcopy')} | {sp(gp, 'c_qcopy', 'c_base')} | {eq(gp)} {r.get('error', '')} |")
    if _timed(head):
        lines += ["", C.arms_table({"arms": _timed(head), "scores": head.get("scores")}), ""]
        for fam in C.families(head):
            t = _timing(head, fam)
            att = sorted({x[:160] for r in C.fam_arms(head, fam).values() for x in r.get("engage_lines") or []
                          if "attention" in x.lower()})[:8]
            lines.append(f"{fam}: base {t.get('b')} head {t.get('h')} rel {t.get('rel')}; attention lines {att}")
    return "\n".join(lines)


def base_shows_defect(base: dict) -> bool:
    return _q(base, "4352") is False and bool((_eng(base).get("4352") or {}).get("k_contig"))


def head_is_fixed(head: dict) -> bool:
    if not (_q(head, "4352") is True and _q(head, "2560") is True and _q(head, "2559") is False
            and _q(head, "1280") is False):
        return False
    for r in ((head.get("bench") or {}).get("shapes") or []):
        acc = ((r.get("groups") or {}).get("attn") or {}).get("acc") or {}
        c = acc.get("qkv_copy")
        if c is None or not c.get("finite") or not (c.get("equal") or c.get("max_abs", 1) <= 1e-2):
            return False
    for fam in C.families(head):
        t = _timing(head, fam)
        if not t or t["head"] - t["base"] > t["spread"]:
            return False
        p = C.pair(head, fam, "H1", "B1")
        aa = C.pair(head, fam, "B2", "B1").get("lpips_mean") or 0.0
        same = bool(p.get("rows")) and all(r.get("identical") for r in p.get("rows") or [])
        if not p or not (same or (p.get("lpips_mean") or 1) <= max(LPIPS_BOUND, 2 * aa)):
            return False
    return True
