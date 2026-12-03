#!/usr/bin/env python3
"""Criteria (zoo #3259, multi-row GGUF GEMV) on gfx1151, base (zoo main) vs head, by test ID.

Regression mode. Head is WORSE when a test that passed at the base fails (or errors) at the head, or a test that only
the head has fails there. Gates: a ROCm GPU visible, each state imported unsloth_zoo from its own checkout, both
suites ran tests, and, where the state's torch has Triton, the head ran the forced multi-row GEMV tests (passed > 0):
without Triton they must skip (AMD's Windows wheels), which the table records.
"""

from __future__ import annotations

import json

TITLE = "unsloth-zoo #3259 multi-row GGUF GEMV on gfx1151, base vs head"
MODE = "regression"
NEEDS = ["rocm", "gpu"]


def _py(o):
    return (o or {}).get("pytest") or {}


def _rows(ids):
    return [t for t in (ids or []) if "gemv_rows" in t]


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        env = o.get("env") or {}
        out.append((f"{name} sees a ROCm GPU", bool(env.get("cuda_available")) and bool(env.get("hip")),
                    json.dumps(env)[:300] if env else str((o.get("venv") or {}).get("error"))[:300]))
        f = str(((o.get("zoo_import") or {}).get("file")) or "")
        ck = str(o.get("checkout") or "<none>")
        same = bool(f) and os_norm(f).startswith(os_norm(ck))
        out.append((f"{name} imported its own unsloth_zoo", same, f or "import failed"))
        p = _py(o)
        n = (p.get("n_passed") or 0) + (p.get("n_failed") or 0)
        out.append((f"{name} suite ran tests", p.get("rc") in (0, 1) and n > 0, f"rc={p.get('rc')} passed={p.get('n_passed')} "
                    f"failed={p.get('n_failed')} skipped={p.get('n_skipped')}"))
    h = obs.get("head") or {}
    hp = _py(h)
    tri = (h.get("env") or {}).get("triton")
    ran = len(_rows(hp.get("passed")))
    skipped = len(_rows(list((hp.get("skipped") or {}).keys())))
    if tri:
        out.append(("head ran the forced multi-row GEMV tests (Triton present)", ran >= 100, f"triton {tri}: {ran} passed, {skipped} skipped"))
    else:
        out.append(("head skipped the multi-row GEMV tests (no Triton)", ran == 0 and skipped > 0, f"no triton: {ran} passed, {skipped} skipped"))
    return out


def os_norm(p: str) -> str:
    return p.replace("\\", "/").lower()


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    b, h = _py(base), _py(head)
    bf = set(b.get("failed") or []) | set(b.get("errors") or [])
    hf = set(h.get("failed") or []) | set(h.get("errors") or [])
    new = sorted(hf - bf)
    if new:
        return True, "failing at the head only: " + ", ".join(f"`{t.split('::')[-1]}`" for t in new[:40])
    head_only = sorted(set(h.get("passed") or []) - set(b.get("passed") or []) - bf)
    return False, (f"no new failures; {len(head_only)} tests pass at the head only ({len(_rows(head_only))} multi-row GEMV); "
                   "failing at both: " + (", ".join(f"`{t.split('::')[-1]}`" for t in sorted(hf & bf)) or "none"))


def table(obs: dict) -> str:
    rows = ["| state | torch | triton | passed | failed | skipped | multi-row GEMV passed |", "|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name) or {}
        p, env = _py(o), (o.get("env") or {})
        rows.append(f"| {name} | {env.get('torch')} | {env.get('triton')} | {p.get('n_passed')} | {p.get('n_failed')} | "
                    f"{p.get('n_skipped')} | {len(_rows(p.get('passed')))} |")
    return "\n".join(rows)
