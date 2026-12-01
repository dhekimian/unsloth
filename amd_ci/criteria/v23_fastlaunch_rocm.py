#!/usr/bin/env python3
"""Criteria (V23): the Triton fast launcher is off on ROCm at the base and on at the head, with the same bytes.

Pairs with probes/v23_fastlaunch_probe.py.
  gates()             every state ran on ROCm, every micro / training arm finished, pytest ran.
  base_shows_defect   the base never takes the fast path on ROCm (_ENABLED False, zero cache hits).
  head_is_fixed       head arms with the launcher on take it (cache hits > 0) and produce the same
                      forward / backward digests as the =0 arms; UNSLOTH_TRITON_FAST_LAUNCH=0 arms take zero hits; the
                      head's fast-launch tests pass.
  table()             per-call launch cost and Qwen3-0.6B LoRA step time per arm (timing is reported,
                      not gated: the ship bar is read from it by hand).
"""
from __future__ import annotations

import statistics

TITLE = "V23 Triton fast launcher on ROCm gfx1151: engagement, bytes, launch cost, LoRA step"
MODE = "differential"
NEEDS: list[str] = ["rocm", "gpu", "exclusive_gpu", "discrete_gpu", "nvidia"]


def _arms(o, key, arm):
    return [r for r in (o.get(key) or []) if r.get("arm") == arm]


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        env = o.get("env") or {}
        out.append((f"{name} on ROCm", bool(env.get("hip")), f"hip={env.get('hip')} arch={env.get('arch')} "
                    f"triton={env.get('triton')} buffer_ops={env.get('amd_use_buffer_ops')}"))
        pt = o.get("pytest") or {}
        out.append((f"{name} pytest ran", pt.get("rc") in (0, 1),
                    f"rc={pt.get('rc')} passed={len(pt.get('passed', []))} failed={len(pt.get('failed', []))}"))
        bad = [r for r in (o.get("micro") or []) + (o.get("train") or []) if r.get("error") or r.get("rc") != 0]
        n = len(o.get("micro") or []) + len(o.get("train") or [])
        out.append((f"{name} every arm finished", n > 0 and not bad,
                    f"{n} arms; failed: " + "; ".join(str(r.get("error") or r.get("rc"))[:200] for r in bad)))
    return out


def base_shows_defect(base):
    m = base.get("micro") or []
    off = m and all(not r.get("fast_enabled") and r.get("cache_hits", 1) == 0 for r in m)
    t = base.get("train") or []
    off_t = t and all(not r.get("fast_enabled") and r.get("cache_hits", 1) == 0 for r in t)
    return bool(off and off_t), "fast launcher off on ROCm at the base (no cache hits)"


def head_is_fixed(head):
    on, off = _arms(head, "micro", "on"), _arms(head, "micro", "off")
    ton, toff = _arms(head, "train", "on"), _arms(head, "train", "off")
    why = []
    if not on or not all(r.get("fast_enabled") and r.get("cache_hits", 0) > 0 for r in on + ton):
        why.append("an 'on' arm took no fast launch")
    if not off or not all(r.get("cache_hits", 1) == 0 for r in off + toff):
        why.append("an UNSLOTH_TRITON_FAST_LAUNCH=0 arm still took the fast path")
    ref = off[0].get("digests") if off else None
    if not ref or any(r.get("digests") != ref for r in on + off):
        why.append("forward / backward digests differ between the fast and the Triton launch")
    if not all(r.get("digests_stable") for r in on + off):
        why.append("digests changed between repeated calls (cached path differs from first call)")
    pt = head.get("pytest") or {}
    if pt.get("failed"):
        why.append("head tests failed: " + ", ".join(pt["failed"]))
    return (not why), "; ".join(why) or "engaged, bitwise equal to base, kill switch honoured, tests pass"


def _med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return statistics.median(xs) if xs else None


def table(obs):
    rows = ["| state / arm | fast | cache hits | rms fwd us | ln fwd us | rms fwd+bwd us | LoRA step ms (runs) | losses equal to base |",
            "|---|---|---|---|---|---|---|---|"]
    base_losses = None
    bt = (obs.get("base") or {}).get("train") or []
    if bt and bt[0].get("losses"):
        base_losses = bt[0]["losses"]
    for name in ("base", "head"):
        o = obs.get(name) or {}
        for arm in ("base", "off", "on"):
            m, t = _arms(o, "micro", arm), _arms(o, "train", arm)
            if not m and not t:
                continue
            f = lambda k: _med([(r.get("timing") or {}).get(k, {}).get("median_us") for r in m])
            fmt = lambda v: f"{v:.2f}" if v is not None else "-"
            steps = [r.get("median_step_s") for r in t]
            st = ", ".join(f"{s * 1e3:.1f}" for s in steps if s)
            eq = [r.get("losses") == base_losses for r in t] if base_losses else []
            rows.append(f"| {name} / {arm} | {[bool(r.get('fast_enabled')) for r in m][:1]} | "
                        f"{[r.get('cache_hits') for r in m + t]} | {fmt(f('rms_fwd'))} | {fmt(f('ln_fwd'))} | "
                        f"{fmt(f('rms_fwd_bwd'))} | {fmt(_med([s * 1e3 for s in steps if s]))} ({st}) | {eq} |")
    bm = ((obs.get("base") or {}).get("micro") or [{}])[0].get("digests")
    hm = [r.get("digests") == bm for r in (obs.get("head") or {}).get("micro") or []]
    rows.append("")
    rows.append(f"head micro digests equal to base: {hm}")
    pt = {n: (obs.get(n) or {}).get("pytest") or {} for n in ("base", "head")}
    rows.append("")
    for n, p in pt.items():
        rows.append(f"{n} pytest: passed {len(p.get('passed', []))}, failed {p.get('failed')}, skipped {len(p.get('skipped', {}))}")
    return "\n".join(rows)
