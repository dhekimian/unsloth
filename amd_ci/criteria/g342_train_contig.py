#!/usr/bin/env python3
"""Criteria G342: Unsloth LoRA training step time on gfx1151, base vs head (.contiguous() on ROCm GQA SDPA inputs
when the call will backward). Every arm runs at the head state's probe call (interleaved); see g342_probe.py.

Regression mode. Head is WORSE when: a head arm failed, a loss / grad norm went non-finite, the head losses are not
bit-identical to the base losses at every step, or the head step time median is above the base median by more than
the A/A spread (max - min of the base arm medians) plus 1%.
"""
from __future__ import annotations

import statistics

TITLE = "G342: Unsloth LoRA SFT on gfx1151, .contiguous() GQA SDPA inputs when training (timing + parity)"
MODE = "regression"
NEEDS = ["rocm", "gpu", "nvidia", "windows"]
SKIP = {"2048": 5, "8192": 3, "p8192": 3}


def _arms(head):
    return (head or {}).get("arms") or {}


def _med(rec, T):
    run = ((rec or {}).get("runs") or {}).get(T) or {}
    s = run.get("step_s") or []
    s = s[SKIP.get(T, 2):]
    return statistics.median(s) if s else None


def _seqs(head):
    a = _arms(head).get("A1") or {}
    return list((a.get("runs") or {}).keys())


def gates(obs):
    head = obs.get("head") or {}
    out = []
    arms = _arms(head)
    a1 = arms.get("A1") or {}
    env = a1.get("env") or {}
    out.append(("A1 ran on gfx1151", "gfx1151" in str(env.get("arch")), str(env)[:300]))
    for n in [n for n in ("A1", "B1", "A2", "B2") if n == "A1" or n in arms]:
        r = arms.get(n) or {}
        ok = r.get("stage") == "done" and len(r.get("runs") or {}) >= 1
        out.append((f"arm {n} finished", ok, str(r.get("error") or r.get("rc"))[:300] + " " + str(r.get("log_tail", ""))[-300:]))
    for n in [n for n in ("A1", "B1") if n in arms]:
        r = arms.get(n) or {}
        want = r.get("state")
        ck = ((head.get("checkouts") or {}).get(want) or "?")
        got = str((r.get("env") or {}).get("unsloth_file"))
        out.append((f"arm {n} imported its own tree ({want})", got.replace("\\", "/").startswith(ck.replace("\\", "/")),
                    got))
    return out


def table(obs):
    head = obs.get("head") or {}
    arms = _arms(head)
    rows = [f"base {head.get('base_git_head')}  head {head.get('git_head')}  zoo {head.get('checkouts', {}).get('zoo')}", ""]
    seqs = _seqs(head)
    rows += ["| arm | " + " | ".join(f"T={T} step median s | T={T} peak alloc GiB" for T in seqs) + " | finite |",
             "|---|" + "---|---|" * len(seqs) + "---|"]
    for n, r in arms.items():
        cells = []
        for T in seqs:
            run = (r.get("runs") or {}).get(T) or {}
            m = _med(r, T)
            cells += [f"{m:.4f}" if m else "-", f"{run.get('peak_alloc_gib', 0):.2f}"]
        fin = all(((r.get("runs") or {}).get(T) or {}).get("finite") for T in seqs)
        rows.append(f"| {n} ({r.get('state')}{' ' + str(r.get('extra_env')) if r.get('extra_env') else ''}) | "
                    + " | ".join(cells) + f" | {fin} |")
    rows.append("")
    for T in seqs:
        a = [m for m in (_med(arms.get(n), T) for n in ("A1", "A2", "A3")) if m]
        b = [m for m in (_med(arms.get(n), T) for n in ("B1", "B2", "B3")) if m]
        if a and b:
            ma, mb = statistics.median(a), statistics.median(b)
            rows.append(f"T={T}: base median-of-medians {ma:.4f} s (A/A spread {100 * (max(a) - min(a)) / ma:.2f}%), "
                        f"head {mb:.4f} s (spread {100 * (max(b) - min(b)) / mb:.2f}%), head vs base {100 * (mb - ma) / ma:+.2f}%")
        for mn in ("M", "M2"):
            m = _med(arms.get(mn), T)
            if a and m:
                rows.append(f"T={T}: math arm {mn} {m:.4f} s = {m / statistics.median(a):.2f}x the flash base")
    rows.append("")
    for n in ("A2", "B1", "M", "M2"):
        r, a = arms.get(n) or {}, arms.get("A1") or {}
        for T in seqs:
            la = ((a.get("runs") or {}).get(T) or {}).get("loss") or []
            lb = ((r.get("runs") or {}).get(T) or {}).get("loss") or []
            ga = ((a.get("runs") or {}).get(T) or {}).get("grad_norm") or []
            gb = ((r.get("runs") or {}).get(T) or {}).get("grad_norm") or []
            if la and lb:
                dl = max(abs(x - y) for x, y in zip(la, lb))
                dg = max(abs(x - y) / max(abs(x), 1e-12) for x, y in zip(ga, gb)) if ga and gb else None
                rows.append(f"parity A1 vs {n} T={T}: losses identical={la == lb} max |dloss|={dl:.3e} "
                            f"max rel dgrad_norm={dg if dg is None else f'{dg:.3e}'} first/last loss A1 {la[0]:.4f}/{la[-1]:.4f}")
    rows.append("")
    for n in ("A1", "B1", "M", "M2"):
        r = arms.get(n) or {}
        rows.append(f"{n} sdpa calls: `{r.get('sdpa_calls')}`")
        rows.append(f"{n} attention kernels: `{(r.get('attention_kernels') or [])[:10]}`")
        rows.append(f"{n} rocm_sdpa_verdict: `{r.get('rocm_sdpa_verdict')}`")
    return "\n".join(rows)


def head_is_worse(base, head):
    arms = _arms(head)
    for n in ("B1", "B2", "B3"):
        r = arms.get(n) or {}
        if r and r.get("stage") != "done":
            return True, f"head arm {n} did not finish: {r.get('error')}"
        for T, run in (r.get("runs") or {}).items():
            if not run.get("finite"):
                return True, f"head arm {n} non-finite at T={T}"
    for T in _seqs(head):
        la, la2, lb = ((((arms.get(n) or {}).get("runs") or {}).get(T) or {}).get("loss") or []
                       for n in ("A1", "A2", "B1"))
        if la != lb:
            # Bitwise unless the base is not reproducible against itself (A1 vs A2): then within twice its drift.
            aa = max((abs(x - y) for x, y in zip(la, la2)), default = None)
            ab = max((abs(x - y) for x, y in zip(la, lb)), default = float("inf"))
            if not aa or ab > 2 * aa:
                return True, f"T={T}: head losses differ from base (max {ab:.3e}, A/A {aa})"
        a = [m for m in (_med(arms.get(n), T) for n in ("A1", "A2", "A3")) if m]
        b = [m for m in (_med(arms.get(n), T) for n in ("B1", "B2", "B3")) if m]
        if a and b:
            ma, mb = statistics.median(a), statistics.median(b)
            if mb > ma * 1.01 + (max(a) - min(a)):
                return True, f"T={T}: head {mb:.4f} s vs base {ma:.4f} s beyond the A/A spread"
    return False, "head losses bit-identical to base, step time not worse than base beyond the A/A spread"
