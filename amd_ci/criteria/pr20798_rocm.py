#!/usr/bin/env python3
"""Criteria (unsloth PR 20798): fp8 `_FP8_RN_CAST` gated on is_rocm_torch, on gfx1151 ROCm.

Differential mode.
  base shows the defect: a test in tests/test_rocm_torch_gates.py fails (fp8.py reads torch.version.hip directly).
  head (and merge) fixed: no test in tests/test_rocm_torch_gates.py fails, _FP8_RN_CAST is False on this ROCm torch
    (the cvt.rn inline PTX path is never taken on HIP), no other selected test fails that did not fail at base
    (checked in head_is_fixed via the failing set recorded beside it; see table).
Gates: each state's cell imported unsloth from its own checkout on a HIP torch with a gfx1151 device; pytest ran
and collected tests at every state.
act_quant vs torch's cast is reported in the table, not judged: the kernel is identical at both states on HIP.
"""

from __future__ import annotations

TITLE = "unsloth PR 20798: fp8 _FP8_RN_CAST gated on is_rocm_torch, gfx1151 ROCm"
MODE = "differential"
# nvidia: the cvt.rn PTX path the flag selects is CUDA sm89+ only; unreachable here.
NEEDS = ["rocm", "gpu", "nvidia"]
GATES_FILE = "tests/test_rocm_torch_gates.py"
_BASE_FAILED: set = set()


def _p(o):
    return (o or {}).get("pytest") or {}


def _c(o):
    return (o or {}).get("cell") or {}


def _bad(p):
    return set(p.get("failed") or []) | set(p.get("errors") or [])


def gates(obs):
    out = []
    for name in ("base", "head", "merge"):
        o = obs.get(name)
        if o is None:
            continue
        c = _c(o)
        ck = str(o.get("checkout") or "<none>")
        f = str(c.get("fp8_file") or "")
        out.append((f"{name} cell imported its own unsloth.kernels.fp8", f.startswith(ck) and c.get("stage") == "done",
                    f or f"stage={c.get('stage')} rc={c.get('rc')} {c.get('error') or ''}"[:300]))
        out.append((f"{name} on a HIP torch with a gfx1151 GPU", bool(c.get("hip")) and bool(c.get("cuda_available"))
                    and str(c.get("arch") or "").startswith("gfx1151"),
                    f"torch={c.get('torch')} hip={c.get('hip')} arch={c.get('arch')} triton={c.get('triton')}"))
        p = _p(o)
        n = sum(int(p.get(k) or 0) for k in ("n_passed", "n_failed", "n_skipped", "n_error"))
        out.append((f"{name} pytest ran and collected", p.get("rc") in (0, 1) and n > 0,
                    f"rc={p.get('rc')} passed={p.get('n_passed')} failed={p.get('n_failed')} "
                    f"skipped={p.get('n_skipped')} errors={p.get('n_error')}"))
    _BASE_FAILED.clear()
    _BASE_FAILED.update(_bad(_p(obs.get("base"))))
    return out


def base_shows_defect(base):
    bad = sorted(t for t in _bad(_p(base)) if t.startswith(GATES_FILE))
    return bool(bad), ("base fails " + ", ".join(bad)) if bad else "no test_rocm_torch_gates failure at base"


def _fixed(o, name):
    p, c = _p(o), _c(o)
    problems = []
    gate_fail = sorted(t for t in _bad(p) if t.startswith(GATES_FILE))
    if gate_fail:
        problems.append("rocm gate tests fail: " + ", ".join(gate_fail))
    if c.get("FP8_RN_CAST") is not False:
        problems.append(f"_FP8_RN_CAST={c.get('FP8_RN_CAST')} on HIP")
    new = sorted(_bad(p) - _BASE_FAILED)
    if new:
        problems.append("failing here, not at base: " + ", ".join(new))
    if problems:
        return False, f"{name}: " + "; ".join(problems)
    return True, f"{name}: rocm gate tests pass, _FP8_RN_CAST False, no new failures"


def head_is_fixed(head):
    return _fixed(head, "head")


def state_is_fixed(name, o):
    return _fixed(o, name)


def table(obs):
    rows = ["| state | torch | hip | is_rocm_torch | _FP8_RN_CAST | rn_cast(cuda tensor) | act_quant ran | tie-band mismatches vs torch cast (cpu / gpu) | random bf16 mismatches | pytest passed / failed / skipped | failing tests |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head", "merge"):
        o = obs.get(name)
        if o is None:
            continue
        c, p = _c(o), _p(o)
        aq = c.get("act_quant") or {}
        tb, rb = aq.get("tie_band") or {}, aq.get("random_bf16") or {}
        ran = aq.get("ran") if aq.get("ran") else f"NO {aq.get('error') or aq.get('skipped')}"[:160]
        bad = ", ".join(f"`{t}`" for t in sorted(_bad(p))) or "none"
        rows.append(f"| {name} | {c.get('torch')} | {c.get('hip')} | {c.get('is_rocm_torch')} | {c.get('FP8_RN_CAST')} "
                    f"| {c.get('rn_cast_for_cuda_tensor')} | {ran} | {tb.get('mismatch_vs_torch_cpu_cast')} / "
                    f"{tb.get('mismatch_vs_torch_gpu_cast')} of {tb.get('n')} | {rb.get('mismatch_vs_torch_cast')} of {rb.get('n')} "
                    f"| {p.get('n_passed')} / {p.get('n_failed')} / {p.get('n_skipped')} | {bad} |")
    return "\n".join(rows)
