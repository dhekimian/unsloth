#!/usr/bin/env python3
"""Criteria: S22-E-12 rank-gated after-reduction LoRA on ROCm (block_r >= 64), Unsloth decode throughput.

  base_shows_defect  base kernel at LoRA rank 64 fails a #19228 edge case (per-split LoRA term)
  head_is_fixed      head kernel passes both edge cases at rank 64, and pytest has no failure
Decode tok/s per rank / batch (two processes per state = A/A) is reported in the table for the reader.
Gates: ROCm gfx1151, unsloth + kernel from the state's checkout, gate flag matches the state, every run
completed with 256 new tokens and the kernel engaged (eager call count > 0), pytest ran."""
from __future__ import annotations

import os


def _n(p):
    return os.path.normcase(os.path.normpath(str(p)))

TITLE = "S22-E-12b: ROCm skinny decode linear, rank-gated after-reduction LoRA, decode throughput (gfx1151)"
MODE = "differential"
NEEDS = ["rocm", "gpu", "exclusive_gpu", "nvidia", "windows"]


def _lines(o, t):
    return [x for r in (o or {}).get("runs") or [] for x in (r.get("lines") or {}).get(t, [])]


def gates(obs):
    out = []
    for name, want in (("base", False), ("head", True)):
        o = obs.get(name) or {}
        ck = str(o.get("checkout") or "<none>")
        hs = _lines(o, "HEADER")
        runs = o.get("runs") or []
        out.append((f"{name} all 9 processes completed", len(runs) == 9 and all(r.get("done") for r in runs),
                    str([(r.get("tag"), r.get("rc"), str(r.get("stderr_tail"))[-200:]) for r in runs if not r.get("done")])[:600]))
        out.append((f"{name} ROCm gfx1151", bool(hs) and all(h.get("hip") and "gfx1151" in str(h.get("arch")) for h in hs),
                    str(hs[:1])[:300]))
        out.append((f"{name} unsloth + kernel from own checkout",
                    bool(hs) and all(_n(h.get("unsloth")).startswith(_n(ck)) and _n(h.get("kernel")).startswith(_n(ck)) for h in hs),
                    str(hs[:1])[:300]))
        out.append((f"{name} gate flag matches", bool(hs) and all(h.get("gated") is want for h in hs), str(want)))
        gens = _lines(o, "GEN")
        out.append((f"{name} 16 decode runs, 256 tokens, kernel engaged",
                    len(gens) == 16 and all(g["new_tokens"] == 256 and g["kernel_calls"] > 0 for g in gens),
                    str([(g["R"], g["bs"], g["new_tokens"], g["kernel_calls"]) for g in gens])[:400]))
        p = o.get("pytest") or {}
        out.append((f"{name} pytest ran", p.get("rc") in (0, 1) and p.get("n_passed", 0) > 0,
                    f"rc={p.get('rc')} passed {p.get('n_passed', 0)} failed {p.get('n_failed', 0)}"))
    return out


def _edge_ok(o, R):
    e = [x for x in _lines(o, "EDGE") if x["R"] == R]
    return bool(e) and all(x["cancel_ok"] and x["overflow_ok"] for x in e)


def base_shows_defect(base):
    return bool(_lines(base, "EDGE")) and not _edge_ok(base, 64)


def head_is_fixed(head):
    p = head.get("pytest") or {}
    return _edge_ok(head, 64) and not (p.get("failed") or p.get("errors"))


def table(obs):
    rows = ["| state | R | dtype | cancel ok | overflow ok | NaN |", "|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for e in _lines(obs.get(name), "EDGE"):
            rows.append(f"| {name} | {e['R']} | {e['dtype']} | {e['cancel_ok']} | {e['overflow_ok']} | {e['overflow_nan']} |")
    rows += ["", "| R | bs | base tok/s a / b | head tok/s a / b | head vs base % (medians of a,b) | base A/A % | head A/A % | same first tokens |",
             "|---|---|---|---|---|---|---|---|"]
    g = {}
    for name in ("base", "head"):
        for r in (obs.get(name) or {}).get("runs") or []:
            for x in (r.get("lines") or {}).get("GEN", []):
                g.setdefault((x["R"], x["bs"]), {}).setdefault(name, []).append(x)
    for (R, bs), d in sorted(g.items()):
        b, h = d.get("base", []), d.get("head", [])
        if len(b) < 2 or len(h) < 2:
            continue
        bm, hm = sum(x["tok_s"] for x in b) / 2, sum(x["tok_s"] for x in h) / 2
        same = len({tuple(x["first_tokens"]) for x in b + h}) == 1
        rows.append(f"| {R} | {bs} | {b[0]['tok_s']:.1f} / {b[1]['tok_s']:.1f} | {h[0]['tok_s']:.1f} / {h[1]['tok_s']:.1f} | "
                    f"{(hm / bm - 1) * 100:+.2f} | {(b[1]['tok_s'] / b[0]['tok_s'] - 1) * 100:+.2f} | "
                    f"{(h[1]['tok_s'] / h[0]['tok_s'] - 1) * 100:+.2f} | {same} |")
    rows += ["", "| state | pytest passed | failed | skipped | failing |", "|---|---|---|---|---|"]
    for name in ("base", "head"):
        p = (obs.get(name) or {}).get("pytest") or {}
        bad = ", ".join(t.split("::")[-1] for t in p.get("failed", []) + p.get("errors", [])) or "none"
        rows.append(f"| {name} | {p.get('n_passed', 0)} | {p.get('n_failed', 0)} | {p.get('n_skipped', 0)} | {bad} |")
    hs = _lines(obs.get("head"), "HEADER")
    if hs:
        rows += ["", f"Head: {hs[0]}"]
    return "\n".join(rows)
