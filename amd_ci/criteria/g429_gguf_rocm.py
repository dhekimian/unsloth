#!/usr/bin/env python3
"""Criteria (unsloth #20836 as merged, G429): packed GGUF LoRA routes products through the opaque
unsloth::gguf_cached_mm / gguf_cached_dense ops so a compiled block saves no dense weight for backward, gfx1151 ROCm.

Differential mode, base = 83da3ad0 (first parent), head = 548d93c6 (merge commit).
  base_shows_defect: the base cell finished on gfx1151 with the torch reference decode and its largest step peak above
    the step start exceeds the model's total dense GGUF weight size (the decoded weights are held for backward).
  head_is_fixed: the head cell finished, ran the opaque op implementations (engagement > 0), its largest step peak is
    below the dense weight size; the kill-switch arm (UNSLOTH_NF4_DEQUANT_CACHE=0) ran no opaque op; and the head's
    three test files ran with passes and no failures / errors.
  head_is_worse: a step's loss differs from the base by more than 2e-2 relative, or the head's peak exceeds the base's.
"""
from __future__ import annotations

TITLE = "unsloth #20836 (merged 548d93c6 vs 83da3ad0): packed GGUF LoRA opaque cached ops, gfx1151 ROCm"
MODE = "differential"
NEEDS = ["rocm", "gpu", "nvidia", "windows"]


def _c(o, key = "cell"):
    return (o or {}).get(key) or {}


def _done(c):
    return c.get("stage") == "done" and not c.get("error") and bool(c.get("steps"))


def _peak(c):
    return max((s.get("peak_above_start_gb") or 0.0) for s in c.get("steps") or [{}])


def _eng(c):
    return int((c.get("engagement") or {}).get("impl_calls", 0) or 0)


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        c = _c(o)
        f = str(c.get("unsloth_file") or "")
        out.append((f"{name} cell imported the state's unsloth", bool(f) and f.startswith(str(o.get("checkout"))),
                    f or f"stage={c.get('stage')} {str(c.get('error') or '')[-300:]}"))
        out.append((f"{name} cell ran on gfx11", str(c.get("arch") or "").startswith("gfx11"), str(c.get("arch"))))
    b = _c(obs.get("base"))
    out.append(("base cell finished", _done(b), f"stage={b.get('stage')} {str(b.get('error') or '')[-400:]}"))
    out.append(("base decoded with the torch reference (the defect's precondition)", b.get("gguf_ops") == "reference",
                str(b.get("gguf_ops"))))
    out.append(("base tests are the head's copies", all(not str(v).startswith("MISSING")
                for v in ((obs.get("base") or {}).get("tests_from") or {"x": "MISSING"}).values()),
                str((obs.get("base") or {}).get("tests_from"))))
    return out


def base_shows_defect(base):
    c = _c(base)
    return _done(c) and _peak(c) > float(c.get("dense_weight_gb") or 1e9)


def head_is_fixed(head):
    c, k = _c(head), _c(head, "cell_killswitch")
    p = (head or {}).get("pytest") or {}
    return (_done(c) and _eng(c) > 0 and _peak(c) < float(c.get("dense_weight_gb") or 0)
            and _done(k) and _eng(k) == 0
            and p.get("rc") == 0 and p.get("n_passed", 0) > 0 and p.get("n_failed", 0) == 0 and p.get("n_errors", 0) == 0)


def head_is_worse(base, head):
    sb, sh = _c(base).get("steps") or [], _c(head).get("steps") or []
    if not sh:
        return True, "head produced no steps"
    if len(sb) != len(sh):
        return False, "base has no steps to compare"
    rel = max(abs(x["loss"] - y["loss"]) / max(abs(x["loss"]), 1e-6) for x, y in zip(sb, sh))
    worse_peak = _peak(_c(head)) > _peak(_c(base)) + 0.05
    return rel > 2e-2 or worse_peak, f"max rel loss diff {rel:.3e}; step peak base {_peak(_c(base)):.2f} GB head {_peak(_c(head)):.2f} GB"


def table(obs):
    rows = ["| state / arm | torch / hip | gguf ops | dense weights (GB) | opaque impl calls | per-step peak above start GB | "
            "losses | s/step | pytest |", "|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head", "merge"):
        o = obs.get(name)
        if not o:
            continue
        p = o.get("pytest") or {}
        for key in ("cell", "cell_killswitch"):
            c = o.get(key)
            if not c:
                continue
            st = c.get("steps") or []
            f = lambda k, d = 2: ", ".join(f"{s.get(k, 0):.{d}f}" for s in st) or f"{c.get('stage')} {str(c.get('error') or '')[-150:]}"
            pt = (f"{p.get('n_passed', 0)} passed, {p.get('n_failed', 0)} failed, {p.get('n_errors', 0)} errors, "
                  f"{p.get('n_skipped', 0)} skipped" if p else "n/a") if key == "cell" else "-"
            label = name if key == "cell" else f"{name} (UNSLOTH_NF4_DEQUANT_CACHE=0)"
            rows.append(f"| {label} | {c.get('torch')} / {c.get('hip')} | {c.get('gguf_ops')} | {c.get('dense_weight_gb') or 0:.2f} "
                        f"| {_eng(c)} | {f('peak_above_start_gb')} | {f('loss', 4)} | {f('s', 1)} | {pt} |")
    for name in ("base", "head"):
        p = (obs.get(name) or {}).get("pytest") or {}
        if p.get("failed"):
            rows.append(f"\n{name} failing test ids: " + ", ".join(f"`{x}`" for x in p["failed"][:40]))
    return "\n".join(rows)
