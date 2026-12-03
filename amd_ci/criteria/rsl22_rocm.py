#!/usr/bin/env python3
"""Criteria: ROCm split-K skinny decode linear adds the LoRA term after the split reduction (S22-E-12).

  base_shows_defect  the base tree (LoRA per split on HIP) fails a #19228 edge case on gfx1151
                     (+/-2^22 cancellation rounds the 2^-8 LoRA term away, or per-split scale overflow -> NaN)
  head_is_fixed      the head tree passes both edge cases in bf16 and fp16, its accuracy vs fp64 is within
                     1.05x of the per-split variant on every Qwen3-0.6B shape, and pytest has no failure
Timing (decode step, HIP graphs) is reported in the table with the A/A spread; it is judged by the reader.
Gates: ROCm gfx1151, each state imported its own checkout's kernel, the tree's flag matches the state, all
cell sections ran, pytest ran and collected."""
from __future__ import annotations

import statistics

TITLE = "S22-E-12: ROCm skinny decode linear, LoRA after the split-K reduction (gfx1151)"
MODE = "differential"
NEEDS = ["rocm", "gpu", "exclusive_gpu", "nvidia", "windows"]


def _run(o):
    return (o or {}).get("run") or {}


def gates(obs):
    out = []
    for name, want_on in (("base", False), ("head", True)):
        o = obs.get(name) or {}
        r = _run(o)
        h = r.get("header") or {}
        ck = str(o.get("checkout") or "<none>")
        out.append((f"{name} ran on ROCm gfx1151", bool(h.get("hip")) and "gfx1151" in str(h.get("arch")),
                    str(h)[:300] or f"rc={r.get('rc')} {str(r.get('stderr_tail'))[-400:]}"))
        out.append((f"{name} kernel from its own checkout", str(h.get("tree_file", "")).startswith(ck),
                    f"{h.get('tree_file')} vs {ck}"))
        out.append((f"{name} tree flag matches state", h.get("tree_after_reduce_on_hip") is want_on,
                    str(h.get("tree_after_reduce_on_hip"))))
        out.append((f"{name} kernel supported on device", bool(h.get("supported")), str(h.get("supported"))))
        out.append((f"{name} cell completed", bool(r.get("done")) and len(r.get("step") or []) == 24
                    and len(r.get("edge") or []) == 6,
                    f"rc={r.get('rc')} steps={len(r.get('step') or [])} {str(r.get('stderr_tail'))[-300:]}"))
        p = o.get("pytest") or {}
        out.append((f"{name} pytest ran and collected", p.get("rc") in (0, 1) and p.get("n_passed", 0) > 0,
                    f"rc={p.get('rc')} passed {p.get('n_passed', 0)} failed {p.get('n_failed', 0)}"))
    return out


def _edge_fail(o, vn):
    return [e for e in _run(o).get("edge") or [] if e["variant"] == vn and not (e["cancel_ok"] and e["overflow_ok"])]


def base_shows_defect(base):
    return bool(_edge_fail(base, "tree"))


def head_is_fixed(head):
    r = _run(head)
    acc = r.get("acc") or []
    p = head.get("pytest") or {}
    return (not _edge_fail(head, "tree") and len(r.get("edge") or []) == 6 and acc
            and all(a["err_tree"] <= a["err_off"] * 1.05 + 1e-7 for a in acc)
            and not (p.get("failed") or p.get("errors")))


def _pct(a, b):
    return (a / b - 1.0) * 100.0


def table(obs):
    rows = ["### Edge cases (#19228) on the ROCm schedule (N=100, K=512, split 2)", "",
            "| state | variant | dtype | split | cancel ok | values | overflow ok | NaN | values |", "|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for e in _run(obs.get(name)).get("edge") or []:
            rows.append(f"| {name} | {e['variant']} | {e['dtype']} | {e['split']} | {e['cancel_ok']} | {e['cancel_vals']} | "
                        f"{e['overflow_ok']} | {e['overflow_nan']} | {e['overflow_vals']} |")
    rows += ["", "### Accuracy vs fp64 (mean rel err), worst ratios", ""]
    for name in ("base", "head"):
        acc = _run(obs.get(name)).get("acc") or []
        if acc:
            worst = max(acc, key = lambda a: a["err_on"] / max(a["err_off"], 1e-30))
            best = min(acc, key = lambda a: a["err_on"] / max(a["err_off"], 1e-30))
            nd = sum(a["off_vs_on_ndiff"] for a in acc)
            vs_blas = max(a["err_on"] / max(a["err_blas"], 1e-30) for a in acc)
            rows.append(f"- {name}: {len(acc)} cases; on/off err ratio max {worst['err_on']/max(worst['err_off'],1e-30):.3f} "
                        f"({worst['proj']} M{worst['M']} r{worst['R']} {worst['kind']} {worst['dtype']}), min "
                        f"{best['err_on']/max(best['err_off'],1e-30):.3f}; on/blas max {vs_blas:.3f}; differing outputs off vs on {nd}")
    rows += ["", "### Decode step (28 x 7 linears, HIP graph), us, median of rounds; delta vs off; A/A = tree vs tree_aa and off spread", "",
             "| state | R | M | off | on | on % | rn128 % | rn64 % | blas | tree vs tree_aa % | off spread % |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for s in _run(obs.get(name)).get("step") or []:
            md, sm = s["median"], s["samples"]
            off = md["off"]
            spread = (max(sm["off"]) - min(sm["off"])) / off * 100
            rows.append(f"| {name} | {s['R']} | {s['M']} | {off:.0f} | {md['on']:.0f} | {_pct(md['on'], off):+.1f} | "
                        f"{_pct(md['on_rn128'], off):+.1f} | {_pct(md['on_rn64'], off):+.1f} | {md['blas']:.0f} | "
                        f"{_pct(md['tree'], md['tree_aa']):+.1f} | {spread:.1f} |")
        st = _run(obs.get(name)).get("step") or []
        if st:
            for k in ("on", "on_rn128", "on_rn64", "tree_aa"):
                ref = "tree" if k == "tree_aa" else "off"
                d = [_pct(s["median"][k], s["median"][ref]) for s in st]
                rows.append(f"\n{name} {k} vs {ref}: median {statistics.median(d):+.2f}%, min {min(d):+.2f}%, max {max(d):+.2f}%")
    rows += ["", "### Per projection (28 layers), r32", "", "| state | M | proj | off us | on % | rn128 % | rn64 % | A/A % |", "|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for s in _run(obs.get(name)).get("proj") or []:
            md = s["median"]
            rows.append(f"| {name} | {s['M']} | {s['proj']} | {md['off']:.0f} | {_pct(md['on'], md['off']):+.1f} | "
                        f"{_pct(md['on_rn128'], md['off']):+.1f} | {_pct(md['on_rn64'], md['off']):+.1f} | {_pct(md['tree'], md['tree_aa']):+.1f} |")
    rows += ["", "### Eager (no graph), r32", ""]
    for name in ("base", "head"):
        for s in _run(obs.get(name)).get("eager") or []:
            rows.append(f"- {name} M{s['M']}: {({k: round(v) for k, v in s['median'].items()})}")
    rows += ["", "| state | pytest passed | failed | skipped | failing |", "|---|---|---|---|---|"]
    for name in ("base", "head"):
        p = (obs.get(name) or {}).get("pytest") or {}
        bad = ", ".join(t.split("::")[-1] for t in p.get("failed", []) + p.get("errors", [])) or "none"
        rows.append(f"| {name} | {p.get('n_passed', 0)} | {p.get('n_failed', 0)} | {p.get('n_skipped', 0)} | {bad} |")
    h = _run(obs.get("head")).get("header")
    if h:
        rows += ["", f"Head: {h}"]
    return "\n".join(rows)
