#!/usr/bin/env python3
"""Criteria (G560, unsloth-zoo packed MoE tests vs the LoRA fold), gfx1151 ROCm, base vs head.
Defect: with the Triton grouped GEMM on for every class (UNSLOTH_MOE_GROUPED_TRITON=1), the dense arm folds the LoRA
into its base GEMM, so a bitwise packed-vs-dense test fails at the base. Fixed: the head's file passes in both arms.
Gates: each state imported its own checkout; pytest ran and collected in both arms; the forced arm's base-sized
policy is on (else the fold could not engage and nothing was exercised)."""
from __future__ import annotations

TITLE = "unsloth-zoo packed MoE tests vs the LoRA fold on gfx1151 ROCm, base vs head"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
_RAN = (0, 1)


def _bad(p):
    return sorted(set((p or {}).get("failed") or []) | set((p or {}).get("errors") or []))


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        f = ((o.get("zoo_import") or {}).get("file") or "")
        out.append((f"{name} imported its own unsloth_zoo", f.startswith(str(o.get("checkout") or "?")), f or str(o.get("zoo_import"))[:300]))
        for arm in ("default", "forced"):
            p = o.get(f"pytest_{arm}") or {}
            n = (p.get("n_passed") or 0) + (p.get("n_failed") or 0) + (p.get("n_skipped") or 0)
            out.append((f"{name} {arm} pytest ran and collected", p.get("rc") in _RAN and n > 0,
                        f"rc={p.get('rc')} passed {p.get('n_passed')} failed {p.get('n_failed')} skipped {p.get('n_skipped')}"))
        pol = o.get("policy_forced") or {}
        out.append((f"{name} forced arm puts base-sized GEMMs on Triton", pol.get("many", 0) != 0 and pol.get("few", 0) != 0, str(pol)))
    return out


def base_shows_defect(base):
    bad = [t for t in _bad(base.get("pytest_forced")) if "bitwise" in t or "fp16_compute" in t]
    return bool(bad), "forced arm failing at base: " + (", ".join(bad) or "none")


def head_is_fixed(head):
    bad = _bad(head.get("pytest_forced")) + _bad(head.get("pytest_default"))
    return not bad, "failing at head: " + (", ".join(bad) or "none")


def table(obs):
    rows = ["| state | arm | passed | failed | skipped | failing |", "|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name) or {}
        for arm in ("default", "forced"):
            p = o.get(f"pytest_{arm}") or {}
            rows.append(f"| {name} | {arm} | {p.get('n_passed')} | {p.get('n_failed')} | {p.get('n_skipped')} | "
                        + (", ".join(f"`{t.split('::')[-1]}`" for t in _bad(p)) or "none") + " |")
    return "\n".join(rows)
