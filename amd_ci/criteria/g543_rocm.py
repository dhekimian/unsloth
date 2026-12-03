#!/usr/bin/env python3
"""Criteria: unsloth-zoo one-row GGUF GEMV on gfx1151 (Q8_0 float16 strided-bias test), base (main) vs head
(ROCm takes the flat GEMV layout for every format).

Base shows the defect: test_cuda_strided_bias_matches_reference[8-1] fails, and the exact case's kernel output is
far from the fp64 CPU oracle (max abs error > 1) while the test's own reference matches the oracle.
Head is fixed: every strided-bias, ROCm-route and new every-dtype GEMV test passes, the exact case is within the
test tolerance of the oracle, no kernel-suite test fails at the head that passed at the base, and the diag sweep's
flat-layout cells (the layout ROCm now runs) are all within 1e-2 of max |ref|.
"""
from __future__ import annotations

import json

TITLE = "unsloth-zoo one-row GGUF GEMV on gfx1151: base vs ROCm flat layout"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
_CTX: dict = {}
FAIL_ID = "tests.test_gguf_linear_strided_bias::test_cuda_strided_bias_matches_reference[8-1]"


def _py(o):
    return (o or {}).get("pytest") or {}


def _fails(o):
    p = _py(o)
    return set(p.get("failed") or []) | set(p.get("errors") or [])


def _exact(o):
    return ((o or {}).get("diag") or {}).get("exact_case") or {}


def _flat_bad(o):
    sw = ((o or {}).get("diag") or {}).get("sweep") or {}
    return sorted(k for k, v in sw.items() if k.endswith("|flat") and (v.get("error") or v.get("rel_to_max", 1) > 1e-2
                                                                        or not v.get("finite", False)))


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    _CTX["base_fails"] = _fails(obs.get("base"))
    for name in ("base", "head"):
        o = obs.get(name) or {}
        env = o.get("env") or {}
        out.append((f"{name} sees a ROCm gfx1151 GPU", bool(env.get("cuda_available")) and bool(env.get("hip"))
                    and "gfx1151" in str(env.get("arch")), json.dumps(env)[:300]))
        f = str(((o.get("zoo_import") or {}).get("file")) or "")
        ck = str(o.get("checkout") or "<none>")
        out.append((f"{name} imported its own unsloth_zoo", bool(f) and f.startswith(ck), f or "import failed"))
        p = _py(o)
        out.append((f"{name} suite ran tests", p.get("rc") in (0, 1) and (p.get("n_passed") or 0) > 0,
                    f"rc={p.get('rc')} passed={p.get('n_passed')} failed={p.get('n_failed')} skipped={p.get('n_skipped')}"))
        d = (o.get("diag") or {})
        out.append((f"{name} diag finished", bool(d.get("done")), f"rc={o.get('diag_rc')} cells={len(d.get('sweep') or {})}"))
        tr = (_exact(o).get("test_ref_vs_oracle") or {})
        out.append((f"{name} the test's GPU reference matches the fp64 CPU oracle", tr.get("max_abs", 1) < 1e-3,
                    f"max_abs={tr.get('max_abs')}"))
    return out


def base_shows_defect(base: dict) -> tuple[bool, str]:
    s = _exact(base).get("strided") or {}
    hit = FAIL_ID in _fails(base) and s.get("max_abs", 0) > 1
    return hit, f"{FAIL_ID.split('::')[-1]} failed={FAIL_ID in _fails(base)}; exact case max_abs={s.get('max_abs')} bad_cols={s.get('bad_cols')}"


def head_is_fixed(head: dict) -> tuple[bool, str]:
    p = _py(head)
    hf = _fails(head)
    must = [t for t in (p.get("passed") or []) + sorted(hf) if "strided_bias" in t or "rocm_routes" in t
            or "gemv_vs_fp64_every_dtype" in t]
    s = _exact(head).get("strided") or {}
    new = sorted(hf - _CTX.get("base_fails", set()))
    flat = _flat_bad(head)
    ok = bool(must) and not (hf & set(must)) and s.get("n_bad", 1) == 0 and not new and not flat
    return ok, (f"{len(must)} target tests, failing: {sorted(hf & set(must))[:10]}; exact max_abs={s.get('max_abs')}; "
                f"new failures {new[:10]}; flat cells over 1e-2: {flat[:10]}")


def table(obs: dict) -> str:
    rows = ["| state | torch | triton | passed | failed | exact max_abs | split cells bad | flat cells bad |",
            "|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name) or {}
        p, env = _py(o), (o.get("env") or {})
        sw = ((o.get("diag") or {}).get("sweep") or {})
        sb = [k for k, v in sw.items() if k.endswith("|split") and (v.get("error") or v.get("rel_to_max", 1) > 1e-2)]
        rows.append(f"| {name} | {env.get('torch')} | {env.get('triton')} | {p.get('n_passed')} | {p.get('n_failed')} | "
                    f"{(_exact(o).get('strided') or {}).get('max_abs')} | {len(sb)}: {', '.join(sb[:12])} | {len(_flat_bad(o))} |")
    return "\n".join(rows)
