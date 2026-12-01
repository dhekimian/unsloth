#!/usr/bin/env python3
"""Criteria: does the head prebuilt (b12855-mix) crash or diverge where the base (b12827-mix) does
not? (unslothai/unsloth#20432 / #20480; pairs with probes/llama_heap_probe.py)

MODE regression. REGRESSION when, summed over all rounds of each arm:
  - head llama-server launches that exited on their own (crashed) exceed base's, or
  - a llama-perplexity run crashed on head only, or
  - head vs base PPL differs by > 1% at some small -ub (3..16) while -ub 512 agrees within 0.2%
    (the few-row MMQ path of ggml-org #32224 is the only thing that engages at small ub only).
Gates: every arm listed a ROCm device and ran the same backend asset kind; every planned probe
finished in every state; model weights landed on a ROCm device in each launch that loaded.
"""

from __future__ import annotations

import re

TITLE = "Issues 20432 / 20480: b12827-mix-034de92 (base) vs b12855-mix-86f7dbf (head), Windows ROCm gfx1151"
MODE = "regression"
NEEDS = ["gpu", "integrated_gpu", "windows"]
_OBS: dict = {}


def _states(obs, arm):
    return {n: s for n, s in obs.items() if not n.startswith("_") and isinstance(s, dict) and s.get("arm") == arm}


def _launches(s):
    for probe, res in (s.get("results") or {}).items():
        if probe == "ppl":
            continue
        for name, L in res.items():
            if isinstance(L, dict) and "exit_code" in L:
                yield probe, name, L


def _crashes(obs, arm):
    out = []
    for n, s in _states(obs, arm).items():
        for probe, name, L in _launches(s):
            rc = L.get("exit_code")
            # abnormal = an NTSTATUS exception code (0xC...) on Windows or a signal on Linux; exit 1 is a clean error exit
            if L.get("crashed") and rc is not None and ((rc & 0xFFFFFFFF) >= 0xC0000000 or rc < 0):
                out.append(f"{n}/{probe}/{name} {L.get('exit_hex')} at {L.get('phase')}")
    return out


def _count(obs, arm):
    k = 0
    for s in _states(obs, arm).values():
        k += sum(1 for _ in _launches(s))
    return k


def gates(obs):
    _OBS.clear()
    _OBS.update(obs)
    st = {n: s for n, s in obs.items() if not n.startswith("_") and isinstance(s, dict)}
    out = []
    out.append(("every state listed a ROCm device",
                bool(st) and all(s.get("devices") for s in st.values()),
                "; ".join(f"{n}: {s.get('devices') or s.get('notes')}" for n, s in st.items())[:900]))
    out.append(("every planned probe finished in every state",
                all(s.get("_probe_rc") == 0 and set(s.get("probes_planned") or []) <= set(s.get("probes_done") or [])
                    and s.get("probes_planned") for s in st.values()),
                "; ".join(f"{n}: done {s.get('probes_done')} of {s.get('probes_planned')} notes {s.get('notes')}"
                          for n, s in st.items())[:1500]))
    bad = []
    for n, s in st.items():
        for probe, name, L in _launches(s):
            if L.get("ready") and not any(re.match(r"ROCm\d", k) for k in (L.get("gpu_bufs_mib") or {})):
                bad.append(f"{n}/{probe}/{name}")
    out.append(("weights on a ROCm device in every launch that loaded", not bad, ", ".join(bad) or "all"))
    return out


def _ppl(s, ub):
    return (((s.get("results") or {}).get("ppl") or {}).get(f"ub{ub}") or {})


def table(obs):
    rows = []
    for n, s in obs.items():
        if n.startswith("_") or not isinstance(s, dict):
            continue
        rows.append(f"- `{n}` {s.get('release')} [{s.get('version')}] host {s.get('host')}")
    rows += ["", "| ub | base PPL (rc) | head PPL (rc) | head/base |", "|---|---|---|---|"]
    b, h = obs.get("base") or {}, obs.get("head") or {}
    for ub in (3, 4, 5, 8, 16, 512):
        pb, ph = _ppl(b, ub), _ppl(h, ub)
        r = f"{ph['ppl'] / pb['ppl']:.5f}" if pb.get("ppl") and ph.get("ppl") else "-"
        rows.append(f"| {ub} | {pb.get('ppl')} ({pb.get('rc_hex')}) | {ph.get('ppl')} ({ph.get('rc_hex')}) | {r} |")
    rows += ["", "| state | probe | launch | ready | requests ok/n | drafted/accepted | exit | crashed | phase |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n, s in obs.items():
        if n.startswith("_") or not isinstance(s, dict):
            continue
        for probe, name, L in _launches(s):
            rq = L.get("requests") or []
            ok = sum(1 for r in rq if "error" not in r)
            d = sum(r.get("draft_n") or 0 for r in rq)
            a = sum(r.get("draft_n_accepted") or 0 for r in rq)
            rows.append(f"| {n} | {probe} | {name} | {L.get('ready')} | {ok}/{len(rq)} | {d}/{a} | "
                        f"{L.get('exit_hex')} | {L.get('crashed')} | {L.get('phase')} |")
    return "\n".join(rows)


def head_is_worse(base, head):
    obs = _OBS or {"base": base, "head": head}
    cb, ch = _crashes(obs, "base"), _crashes(obs, "head")
    reasons = []
    if len(ch) > len(cb):
        reasons.append(f"head crashed {len(ch)}/{_count(obs, 'head')} launches vs base {len(cb)}/{_count(obs, 'base')}")
    for ub in (3, 4, 5, 8, 16):
        pb, ph = _ppl(base, ub), _ppl(head, ub)
        if pb.get("rc") == 0 and ph.get("rc") not in (0, None):
            reasons.append(f"llama-perplexity ub {ub} crashed on head only ({ph.get('rc_hex')})")
    p5b, p5h = _ppl(base, 512).get("ppl"), _ppl(head, 512).get("ppl")
    if p5b and p5h and abs(p5h / p5b - 1) < 0.002:
        for ub in (3, 4, 5, 8, 16):
            pb, ph = _ppl(base, ub).get("ppl"), _ppl(head, ub).get("ppl")
            if pb and ph and abs(ph / pb - 1) > 0.01:
                reasons.append(f"PPL ub {ub}: head {ph} vs base {pb} (ub 512 agrees)")
    detail = (f"crashes base: {cb or 'none'}; head: {ch or 'none'}. " + "; ".join(reasons))
    return bool(reasons), detail
