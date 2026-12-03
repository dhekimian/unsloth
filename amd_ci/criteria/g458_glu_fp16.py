#!/usr/bin/env python3
"""Criteria (SwiGLU / GeGLU backward, fp16 dg = DW * g kept in fp32), gfx1151, base vs head.

Differential. The base shows the defect when the fp16 overflow tests fail there (de = inf where the true value is
finite) while the bf16-unchanged tests pass. The head is fixed when every test passes: fp16 overflow cases finite,
bf16 de bitwise equal to the previous kernels (an op-for-op copy in the test), fp16 de no less accurate vs fp64.
Gates: both states ran pytest and collected all 13 tests from their own checkout.
"""
from __future__ import annotations

TITLE = "SwiGLU / GeGLU fp16 backward overflow on gfx1151, base vs head"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
N_TESTS = 13
OVERFLOW = ("test_fp16_de_is_finite_where_the_true_value_is", "test_fp16_traced_swiglu_de_is_finite")


def _n(o):
    return sum((o or {}).get(k, 0) or 0 for k in ("n_passed", "n_failed", "n_skipped", "n_error"))


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        out.append((f"{name} pytest ran", o.get("rc") in (0, 1), f"rc={o.get('rc')} {o.get('stderr_tail', '')[:200]}"))
        out.append((f"{name} collected {N_TESTS} tests, none skipped", _n(o) == N_TESTS and not o.get("n_skipped"),
                    f"passed {o.get('n_passed')} failed {o.get('n_failed')} skipped {o.get('n_skipped')} errors {o.get('n_error')}"))
    return out


def table(obs):
    rows = ["| state | passed | failed | failing tests |", "|---|---|---|---|"]
    for name in ("base", "head", "merge"):
        o = obs.get(name)
        if o:
            f = ", ".join(x.split("::")[-1] for x in o.get("failed", [])) or "none"
            rows.append(f"| {name} | {o.get('n_passed', 0)} | {o.get('n_failed', 0)} | {f} |")
    return "\n".join(rows)


def base_shows_defect(base):
    failed = [f.split("::")[-1] for f in base.get("failed", []) + base.get("errors", [])]
    overflow = [f for f in failed if f.startswith(OVERFLOW)]
    other = [f for f in failed if not f.startswith(OVERFLOW)]
    ok = len(overflow) == 4 and not other
    return ok, f"overflow tests failing: {overflow}; other failures: {other or 'none'}"


def head_is_fixed(head):
    failed = head.get("failed", []) + head.get("errors", [])
    return (not failed and head.get("n_passed") == N_TESTS), f"passed {head.get('n_passed')}, failing: {failed or 'none'}"
