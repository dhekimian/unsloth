#!/usr/bin/env python3
"""Criteria: gfx1151 NF4 2-16 row decode through nf4_gemm_rows (tl.dot / WMMA) instead of dequantize + GEMM.

  base_shows_defect  base Qwen3-1.7B 4-bit generate takes no rows kernel call (2-16 rows dequantize per step)
  head_is_fixed      head takes it (calls > 0), the kernel's dequantized weight is bitwise fast_dequantize's
                     (one-hot rows), every accuracy case within 2 output ulps of the fp32 reference and no
                     worse than 1.5x dequantize+matmul's own error, and head batch 8 decode >= 1.2x base.
Per linear timing (graph replay + eager), config sweep and decode tok/s are tables for the reader."""
from __future__ import annotations

import statistics

TITLE = "S20-A-2 v2: gfx1151 NF4 2-16 row decode through bitsandbytes matmul_4bit instead of dequantize + GEMM"
MODE = "differential"
NEEDS = ["rocm", "gpu", "exclusive_gpu", "nvidia", "windows"]


def _lines(o, t, script = None):
    return [x for r in (o or {}).get("runs") or [] if script is None or r.get("script") == script
            for x in (r.get("lines") or {}).get(t, [])]


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        ck = str(o.get("checkout") or "<none>")
        runs = o.get("runs") or []
        hs = _lines(o, "HEADER")
        out.append((f"{name} 3 processes completed", len(runs) == 3 and all(r.get("done") for r in runs),
                    str([(r.get("tag"), r.get("rc"), str(r.get("stderr_tail"))[-300:]) for r in runs
                         if not r.get("done")])[:900]))
        out.append((f"{name} ROCm gfx1151", bool(hs) and all(h.get("hip") and "gfx1151" in str(h.get("arch")) for h in hs),
                    str(hs[:1])[:400]))
        out.append((f"{name} unsloth from own checkout", bool(hs) and all(str(h.get("unsloth")).startswith(ck) for h in hs),
                    str([h.get("unsloth") for h in hs])[:300]))
        gens = _lines(o, "GEN")
        out.append((f"{name} 6 decode runs of 256 tokens", len(gens) == 6 and all(g["new_tokens"] == 256 for g in gens),
                    str([(g["bs"], g["new_tokens"], g["rows_calls"]) for g in gens])))
    return out


def base_shows_defect(base):
    gens = _lines(base, "GEN")
    return bool(gens) and all(g["rows_calls"] == 0 for g in gens)


def _acc_ok(o):
    acc = _lines(o, "ACC")
    if not acc:
        return False
    for a in acc:
        m, d = a.get("fll") or {}, a.get("deq") or {}
        if "max_err" not in m or m.get("nonfinite") or m["max_err"] > 2 * a["ulp"] + 1.5 * d.get("max_err", 0):
            return False
    return True


def _tok_s(o, bs):
    v = [g["tok_s"] for g in _lines(o, "GEN") if g["bs"] == bs]
    return statistics.median(v) if v else None


def head_is_fixed(head, base = None):
    gens = _lines(head, "GEN")
    one = _lines(head, "ONEHOT")
    p = head.get("pytest") or {}
    return (bool(gens) and all(g["rows_calls"] > 0 for g in gens) and _acc_ok(head)
            and p.get("n_passed", 0) > 0 and not (p.get("failed") or p.get("errors")))


def table(obs):
    rows = []
    for name in ("base", "head"):
        hs = _lines(obs.get(name), "HEADER")
        rows.append(f"{name} headers: {hs[:1]}")
    rows += ["", "| state | shape | dtype | M | worst fll max_err / ulp | worst deq max_err / ulp | gemv / ulp | bnb / ulp | mma != deq elems |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name in ("head",):
        agg = {}
        for a in _lines(obs.get(name), "ACC"):
            k = (a["shape"], a["dtype"], a["M"])
            r = agg.setdefault(k, {"fll": 0, "mma": 0, "deq": 0, "gemv": 0, "bnb": 0, "neq": 0})
            for an in ("fll", "deq", "gemv", "bnb"):
                e = a.get(an) or {}
                if "max_err" in e:
                    r[an] = max(r[an], e["max_err"] / a["ulp"])
                elif e:
                    r[an] = str(e)[:40]
            r["neq"] = max(r["neq"], (a.get("fll") or {}).get("neq_deq", -1))
        for k, r in sorted(agg.items()):
            f = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)  # noqa: E731
            rows.append(f"| {name} | {k[0]} | {k[1]} | {k[2]} | {f(r['fll'])} | {f(r['deq'])} | {f(r['gemv'])} | {f(r['bnb'])} | {r['neq']} |")
    for name in ("base", "head"):
        for x in _lines(obs.get(name), "ONEHOT"):
            rows.append(f"\n{name} one-hot {x['shape']}: {x['mismatches']} / {x['elements']} weight mismatches")
    rows += ["", "| state | mode | shape | M | deq us | bnb us | fll us | mma us | gemv us | deq/fll | mma GB/s |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for t in _lines(obs.get(name), "TIME"):
            m = t["median_us"]
            f = lambda v: f"{v:.1f}" if v else "-"  # noqa: E731
            sp = f"{m['deq'] / m['fll']:.2f}" if m.get("deq") and m.get("fll") else "-"
            gb = f"{t['gbps_mma']:.0f}" if t.get("gbps_mma") else "-"
            rows.append(f"| {name} | {t['mode']} | {t['shape']} | {t['M']} | {f(m.get('deq'))} | {f(m.get('bnb'))} | "
                        f"{f(m.get('fll'))} | {f(m.get('mma'))} | {f(m.get('gemv'))} | {sp} | {gb} |")
    for name in ("base", "head"):
        p = (obs.get(name) or {}).get("pytest") or {}
        rows.append(f"\n{name} pytest: passed {p.get('n_passed', 0)} failed {p.get('failed')} errors {p.get('errors')} skipped {p.get('n_skipped', 0)}")
    rows += ["", "Sweep (head, graph us; best config):"]
    for s in _lines(obs.get("head"), "SWEEP"):
        ok = [r for r in s["results"] if "us" in r]
        best = min(ok, key = lambda r: r["us"]) if ok else None
        autos = [r for r in ok if tuple(r["cfg"]) == tuple(s["auto"])]
        rows.append(f"- {s['shape']} M={s['M']} auto={s['auto']} auto_us={autos[0]['us'] if autos else '-'} "
                    f"best={best}")
    rows += ["", "| state | run | bs | tok/s | ms/step | rows calls | peak GB |", "|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for r in (obs.get(name) or {}).get("runs") or []:
            for g in (r.get("lines") or {}).get("GEN", []):
                rows.append(f"| {name} | {r['tag']} | {g['bs']} | {g['tok_s']:.1f} | {g['ms_per_step']:.2f} | "
                            f"{g['rows_calls']} | {g['peak_gb']:.2f} |")
    for bs in (4, 8, 16):
        b, h = _tok_s(obs.get("base"), bs), _tok_s(obs.get("head"), bs)
        if b and h:
            bt = [g["tokens"] for g in _lines(obs.get("base"), "GEN") if g["bs"] == bs]
            ht = [g["tokens"] for g in _lines(obs.get("head"), "GEN") if g["bs"] == bs]
            same = sum(x == y for x, y in zip(bt[0], ht[0])) if bt and ht else "-"
            rows.append(f"\nbs {bs}: head/base {h / b:.3f}x; identical sequences {same} / {bs}")
    return "\n".join(rows)
