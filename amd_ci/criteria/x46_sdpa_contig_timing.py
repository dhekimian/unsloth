#!/usr/bin/env python3
"""Criteria X46: SDPA GQA contiguity timing on gfx1151 (torch-only bench, run once per state).

The probe's bench does not depend on the state, so base and head are two process replicates of the
same measurement. Regression mode: head is WORSE only if the head replicate failed to produce
timings, or arm A (identical code at both states) moved by more than 15% between replicates
(host noise larger than any effect being judged). The ship decision is read off the table.
"""

from __future__ import annotations

TITLE = "X46: SDPA enable_gqa with non-contiguous vs contiguous Q/K/V on gfx1151 (timing)"
MODE = "regression"
NEEDS = ["rocm", "gpu", "nvidia", "windows"]
SEQS = ("2048", "8192")
ARMS = ("A", "A2", "B", "C")


def _run(o, cfg = "default"):
    return ((o or {}).get("runs") or {}).get(cfg) or {}


def gates(obs):
    out = []
    for name in ("base", "head"):
        r = _run(obs.get(name))
        env = r.get("env") or {}
        out.append((f"{name} bench ran on gfx1151", "gfx1151" in str(env.get("arch")), str(env)[:300]))
        if name == "base":
            for T in SEQS:
                sh = (r.get("shapes") or {}).get(T) or {}
                out.append((f"base T={T} timings present", bool(sh.get("fwd")) and bool(sh.get("fwdbwd")),
                            str(sh.get("error") or r.get("log_tail", ""))[-300:]))
    return out


def table(obs):
    rows = []
    for name in ("base", "head"):
        for cfg in ("default", "aotriton_experimental"):
            r = _run(obs.get(name), cfg)
            if not r:
                continue
            rows += ["", f"### {name} / {cfg}  env={r.get('env')}", "",
                     "| T | mode | " + " | ".join(f"{a} median (min-max) ms" for a in ARMS) + " | B vs A | A2 vs A |",
                     "|---|---|" + "---|" * (len(ARMS) + 2)]
            for T in SEQS:
                sh = (r.get("shapes") or {}).get(T) or {}
                if sh.get("error"):
                    rows.append(f"| {T} | ERROR {sh['error'][:200]} |")
                for m in ("fwd", "fwdbwd"):
                    d = sh.get(m)
                    if not d:
                        continue
                    cells = [f"{d[a]['median_ms']:.3f} ({d[a]['min_ms']:.3f}-{d[a]['max_ms']:.3f})" for a in ARMS]
                    a = d["A"]["median_ms"]
                    rows.append(f"| {T} | {m} | " + " | ".join(cells)
                                + f" | {100 * (d['B']['median_ms'] - a) / a:+.2f}% | {100 * (d['A2']['median_ms'] - a) / a:+.2f}% |")
                if sh.get("kernels"):
                    rows.append(f"\nT={T} kernels: `{sh['kernels']}`\n\nforced A: {sh.get('backends_forced_A')}"
                                f"\n\nforced B: {sh.get('backends_forced_B')}\n\nparity: {sh.get('parity')}\n")
    return "\n".join(rows)


def head_is_worse(base, head):
    b, h = _run(base), _run(head)
    problems, notes = [], []
    for T in SEQS:
        bs, hs = (b.get("shapes") or {}).get(T) or {}, (h.get("shapes") or {}).get(T) or {}
        for m in ("fwd", "fwdbwd"):
            if not (hs.get(m) and bs.get(m)):
                problems.append(f"T={T} {m}: head replicate has no timings ({hs.get('error')})")
                continue
            x, y = bs[m]["A"]["median_ms"], hs[m]["A"]["median_ms"]
            rel = abs(y - x) / x
            notes.append(f"T={T} {m}: arm A base {x:.3f} ms, head {y:.3f} ms ({100 * rel:.1f}%)")
            if rel > 0.15:
                problems.append(f"T={T} {m}: arm A moved {100 * rel:.1f}% between replicates (host noise)")
    return bool(problems), "; ".join(problems + notes)
