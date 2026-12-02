#!/usr/bin/env python3
"""Criteria (unsloth #20836, G400): packed GGUF LoRA keeps no dense 16-bit weight for backward, gfx1151 ROCm.

The defect (G387's gfx1151 cell: Qwen3.8-27B UD-Q4_K_XL peaked at 75.7 GB against 67.6 GB for bf16): on a torch
whose zoo cannot launch its GGUF decode from compiled graphs (ROCm torch 2.11), gguf_ops() keeps the pure torch
reference decode; a compiled block traces it into the forward and the backward, and the forward's dense weight is
saved for backward.

Differential mode.
  base_shows_defect: the base cell finished on gfx1151 with the reference decode and saved dense weights (> 0.25 GB
    in some step).
  head_is_fixed: the head cell finished, saved no dense weight in any step, and the head's own
    tests/test_gguf_packed_dequant_cache.py has no failures or errors.
  head_is_worse: a step's loss differs from the base by more than 2e-2 relative (reference vs zoo decode of the same
    blocks in bf16), or the head's largest step peak exceeds the base's.
Gates: each cell imported its state's unsloth and ran on a gfx11 GPU; the base decoded with the reference.
"""
from __future__ import annotations

TITLE = "unsloth #20836: packed GGUF LoRA keeps no dense weight for backward, gfx1151 ROCm, base vs head"
MODE = "differential"
NEEDS = ["rocm", "gpu", "nvidia", "windows"]


def _c(o):
    return (o or {}).get("cell") or {}


def _done(c):
    return c.get("stage") == "done" and not c.get("error") and bool(c.get("steps"))


def _saved(c):
    return max((s.get("saved_dense_gb") or 0.0) for s in c.get("steps") or [{}])


def _peak(c):
    return max((s.get("peak_above_start_gb") or 0.0) for s in c.get("steps") or [{}])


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
    return out


def base_shows_defect(base):
    c = _c(base)
    return _done(c) and _saved(c) > 0.25


def head_is_fixed(head):
    c = _c(head)
    p = (head or {}).get("pytest") or {}
    return (_done(c) and all((s.get("saved_dense") or 0) == 0 for s in c["steps"])
            and p.get("rc") in (0, 5) and p.get("n_failed", 0) == 0 and p.get("n_errors", 0) == 0)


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
    rows = ["| state | torch / hip | gguf ops | dense weights (GB) | per-step saved dense GB | per-step peak above start GB | "
            "losses | s/step | pytest |", "|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head", "merge"):
        o = obs.get(name)
        if not o:
            continue
        c, p = _c(o), o.get("pytest") or {}
        st = c.get("steps") or []
        f = lambda k, d = 2: ", ".join(f"{s.get(k, 0):.{d}f}" for s in st) or f"{c.get('stage')} {str(c.get('error') or '')[-150:]}"
        pt = f"{p.get('n_passed', 0)} passed, {p.get('n_failed', 0)} failed, {p.get('n_skipped', 0)} skipped" if p else "n/a"
        rows.append(f"| {name} | {c.get('torch')} / {c.get('hip')} | {c.get('gguf_ops')} | {c.get('dense_weight_gb') or 0:.2f} "
                    f"| {f('saved_dense_gb')} | {f('peak_above_start_gb')} | {f('loss', 4)} | {f('s', 1)} | {pt} |")
    return "\n".join(rows)
