#!/usr/bin/env python3
"""Criteria (zoo #3150 follow-up): causal conv1d bwd peak, trainable vs frozen filter, gfx1151 ROCm.

Regression mode. Head is WORSE when, in the head `auto` arm, any case has frozen peak > trainable peak on every
repeat, or frozen dx / dh0 differ bitwise from trainable, or the frozen path did not engage / left dw, or the
kill switch fails. Gates: ROCm gfx1151 venv, each state imported its own unsloth_zoo, every head arm finished all
12 cases without error, and the forced arm really ran the pinned config.
"""
from __future__ import annotations

import json

TITLE = "zoo #3150 follow-up: conv1d bwd peak, trainable vs frozen filter, gfx1151"
MODE = "regression"
NEEDS = ["rocm", "gpu", "nvidia"]


def _arm(o, a):
    return ((o or {}).get("arms") or {}).get(a) or {}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        env = ((o.get("venv") or {}).get("env") or {})
        out.append((f"{name} venv sees a ROCm gfx1151 GPU", bool(env.get("cuda_available")) and bool(env.get("hip"))
                    and str(env.get("arch") or "").startswith("gfx1151"), json.dumps(env)[:300]))
        f = str(((o.get("zoo_import") or {}).get("file")) or "")
        out.append((f"{name} imported its own unsloth_zoo", bool(f) and f.startswith(str(o.get("checkout"))), f))
    for a in ("auto", "forced"):
        arm = _arm(obs.get("head"), a)
        cases = arm.get("cases") or []
        errs = [c for c in cases if c.get("error")]
        out.append((f"head {a} arm ran 12 cases", arm.get("stage") == "done" and len(cases) == 12 and not errs,
                    f"stage={arm.get('stage')} cases={len(cases)} errors={[c.get('error') for c in errs][:2]} {arm.get('error') or ''}"))
    forced = _arm(obs.get("head"), "forced")
    pins = {json.dumps(r.get("best_config"), sort_keys = True) for c in forced.get("cases") or []
            for r in (c.get("trainable") or []) + (c.get("frozen") or [])}
    out.append(("head forced arm ran only the pinned config", len(pins) == 1 and forced.get("forced") is not None,
                f"forced={forced.get('forced')} seen={sorted(pins)[:3]}"))
    return out


def head_is_worse(base, head):
    arm = _arm(head, "auto")
    bad = []
    for c in arm.get("cases") or []:
        tag = f"{c['act']}/{'bias' if c['bias'] else 'nobias'}/{c['mode']}"
        d = c.get("frozen_minus_trainable") or []
        if d and all(x > 0 for x in d):
            bad.append(f"{tag} frozen peak > trainable {d}")
        for e in c.get("equality") or []:
            if e.get("dx") is False or e.get("dh0") is False or e.get("y") is False:
                bad.append(f"{tag} not bitwise {e}")
                break
        if any(r.get("engaged") != 1 or not r.get("dw_none") for r in c.get("frozen") or []):
            bad.append(f"{tag} frozen path not engaged")
    ks = arm.get("kill_switch") or {}
    if not ks.get("ok"):
        bad.append(f"kill switch {ks}")
    return bool(bad), "; ".join(bad) or "frozen <= trainable in every head auto case, bitwise equal, kill switch ok"


def table(obs):
    rows = ["| state | arm | case | frozen - trainable peak (bytes, per repeat) | trainable cfg | frozen cfg |",
            "|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for a in ("auto", "forced"):
            for c in _arm(obs.get(name), a).get("cases") or []:
                tag = f"{c['act']}/{'bias' if c['bias'] else 'nobias'}/{c['mode']}"
                tc = {json.dumps(r.get("best_config"), sort_keys = True) for r in c.get("trainable") or []}
                fc = {json.dumps(r.get("best_config"), sort_keys = True) for r in c.get("frozen") or []}
                rows.append(f"| {name} | {a} | {tag} | {c.get('frozen_minus_trainable') or c.get('error')} | "
                            f"{', '.join(sorted(tc))} | {', '.join(sorted(fc))} |")
    return "\n".join(rows)
