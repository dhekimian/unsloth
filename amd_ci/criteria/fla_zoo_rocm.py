#!/usr/bin/env python3
"""Criteria: unsloth-zoo vendored fla fix on gfx1151 ROCm, by test ID. Pairs with probes/fla_zoo_probe.py.

Differential mode. The PR's added test files run at every state (copied from the head where absent: `borrowed`).
  base shows the defect: a test from a borrowed file fails (or errors) at the base.
  head / merge fixed: nothing fails there that did not also fail at the base, and no test from a borrowed file fails.
Gates: every state's venv sees a ROCm GPU (gfx1151), imported unsloth_zoo from its own checkout, and its pytest ran;
at the head every PR-added file ran at least one test that was not skipped (an all-skipped file is no evidence).
"""

from __future__ import annotations

import json

TITLE = "unsloth-zoo vendored fla fix on gfx1151 ROCm, base vs head"
MODE = "differential"
NEEDS = ["rocm", "gpu", "nvidia"]
_BASE_BAD: set = set()
_BORROWED: list = []


def _py(o):
    return (o or {}).get("pytest") or {}


def _bad(p):
    return set(p.get("failed") or []) | set(p.get("errors") or [])


def _mod(path):
    return path.split("::")[0][:-3].replace("/", ".")


def _in(tid, files):
    cls = tid.split("::")[0]
    return any(cls == _mod(f) or cls.startswith(_mod(f) + ".") for f in files)


def gates(obs):
    out = []
    _BORROWED.clear()
    _BORROWED.extend((obs.get("base") or {}).get("borrowed") or [])
    for name in ("base", "head", "merge"):
        o = obs.get(name)
        if o is None:
            continue
        env = ((o.get("venv") or {}).get("env") or {})
        out.append((f"{name} venv sees a ROCm gfx1151 GPU", bool(env.get("cuda_available")) and bool(env.get("hip"))
                    and str(env.get("arch") or "").startswith("gfx1151"),
                    json.dumps(env)[:300] if env else str((o.get("venv") or {}).get("error"))[:300]))
        f = str(((o.get("zoo_import") or {}).get("file")) or "")
        ck = str(o.get("checkout") or "<none>")
        out.append((f"{name} imported its own unsloth_zoo", bool(f) and f.startswith(ck),
                    f or str((o.get("zoo_import") or {}).get("error"))[-300:]))
        p = _py(o)
        n = (p.get("n_passed") or 0) + (p.get("n_failed") or 0)
        out.append((f"{name} suite ran tests", p.get("rc") in (0, 1) and n > 0,
                    f"rc={p.get('rc')} passed={p.get('n_passed')} failed={p.get('n_failed')} skipped={p.get('n_skipped')}"))
    hp = _py(obs.get("head"))
    for f in _BORROWED:
        ran = [t for t in (hp.get("passed") or []) + sorted(_bad(hp)) if _in(t, [f])]
        out.append((f"head ran a non-skipped test from {f}", bool(ran), f"{len(ran)} ran"))
    _BASE_BAD.clear()
    _BASE_BAD.update(_bad(_py(obs.get("base"))))
    return out


def base_shows_defect(base):
    bad = sorted(t for t in _bad(_py(base)) if _in(t, _BORROWED))
    return bool(bad), ("base fails the PR's tests: " + ", ".join(bad)) if bad else \
        "the PR's tests pass at the base on this host"


def _fixed(o, name):
    p = _py(o)
    problems = []
    new = sorted(_bad(p) - _BASE_BAD)
    if new:
        problems.append("failing here, not at base: " + ", ".join(new))
    pr_bad = sorted(t for t in _bad(p) if _in(t, _BORROWED))
    if pr_bad:
        problems.append("PR tests fail: " + ", ".join(pr_bad))
    if problems:
        return False, f"{name}: " + "; ".join(problems)
    return True, f"{name}: PR tests pass, no new failures"


def head_is_fixed(head):
    return _fixed(head, "head")


def state_is_fixed(name, o):
    return _fixed(o, name)


def table(obs):
    rows = ["| state | torch | triton | passed | failed | skipped | failing tests |", "|---|---|---|---|---|---|---|"]
    for name in ("base", "head", "merge"):
        o = obs.get(name)
        if o is None:
            continue
        p = _py(o)
        env = ((o.get("venv") or {}).get("env") or {})
        bad = ", ".join(f"`{t}`" for t in sorted(_bad(p))) or "none"
        rows.append(f"| {name} | {env.get('torch')} | {env.get('triton')} | {p.get('n_passed')} | {p.get('n_failed')} "
                    f"| {p.get('n_skipped')} | {bad} |")
    for name in ("base", "head", "merge"):
        sk = _py(obs.get(name)).get("skipped") or {}
        if sk:
            reasons: dict = {}
            for t, m in sk.items():
                reasons.setdefault(m, []).append(t)
            rows += ["", f"{name} skips: " + "; ".join(f"{len(v)} x {k!r} ({', '.join(v[:4])})" for k, v in reasons.items())]
    return "\n".join(rows)
