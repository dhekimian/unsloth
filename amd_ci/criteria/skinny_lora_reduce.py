#!/usr/bin/env python3
"""Criteria for probes/skinny_lora_reduce_probe.py (unsloth #21130)."""

from __future__ import annotations

from statistics import median

TITLE = "ROCm skinny decode linear: LoRA term after the split K reduction from rank 64"
MODE = "regression"
NEEDS = ["gpu", "exclusive_gpu"]
RANKS = ("16", "32", "64", "128")


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_") and isinstance(v, dict)}


def _mean(rows, R, arm):
    v = [r[arm] for r in rows if str(r["R"]) == R]
    return sum(v) / len(v) if v else float("nan")


def gates(obs):
    out = []
    for name, o in _states(obs).items():
        out.append((f"{name}: probe ran", "error" not in o, o.get("error", "ok")))
        out.append((f"{name}: ROCm torch on gfx1151", bool(o.get("torch_hip")) and "gfx1151" in str(o.get("gpu")),
                    f"{o.get('torch_hip')} {o.get('gpu')}"))
        out.append((f"{name}: kernel module took the HIP branch", o.get("module_hip") is True, str(o.get("module_hip"))))
        eng = o.get("lora_in_reduce") or {}
        out.append((f"{name}: split K reduce launched at every rank", all(eng.get(R) for R in RANKS), str(eng)))
        out.append((f"{name}: 4 ranks x 2 rows x 2 inputs x 7 projections measured",
                    len(o.get("accuracy") or []) == 112, str(len(o.get("accuracy") or []))))
        out.append((f"{name}: all outputs finite", all(r.get("finite") for r in o.get("accuracy") or []), ""))
        out.append((f"{name}: timing collected", len(o.get("timing_ms") or {}) == 12, str(len(o.get("timing_ms") or {}))))
        out.append((f"{name}: kernel tests ran", o.get("pytest_rc") in (0, 1)
                    and (o.get("pytest_counts") or {}).get("total", 0) > (o.get("pytest_counts") or {}).get("skipped", 0),
                    f"rc={o.get('pytest_rc')} {o.get('pytest_counts')}"))
    return out


def table(obs):
    rows = ["| state | rank | reduce variant | mean max err state / forced reduce / torch | step ms state vs forced reduce (M=1,4,8; median) |",
            "|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        acc = o.get("accuracy") or []
        for R in RANKS:
            eng = (o.get("lora_in_reduce") or {}).get(R)
            err = " / ".join(f"{_mean(acc, R, a):.3e}" for a in ("state", "reduce", "torch"))
            t = []
            for M in (1, 4, 8):
                d = (o.get("timing_ms") or {}).get(f"r{R}_m{M}") or {}
                if d.get("state") and d.get("reduce"):
                    s, r = median(d["state"]), median(d["reduce"])
                    t.append(f"{s:.2f} / {r:.2f} ({(r / s - 1) * 100:+.1f}%)")
            rows.append(f"| {name} | {R} | {eng} | {err} | {'; '.join(t)} |")
        rows.append(f"| {name} | pytest | | {o.get('pytest_counts')} failed: {len(o.get('pytest_failed') or [])} | |")
    return "\n".join(rows)


def head_is_worse(base, head):
    bad, notes = [], []
    be, he = base.get("lora_in_reduce") or {}, head.get("lora_in_reduce") or {}
    if any(any(be.get(R) or []) for R in RANKS):
        notes.append(f"base already reduced the LoRA term on HIP: {be}")
    want = {R: [int(R) >= 64] for R in RANKS}
    if {R: he.get(R) for R in RANKS} != want:
        bad.append(f"head reduce variants {he} != expected {want}")
    for R in RANKS:
        b, h = _mean(base.get("accuracy") or [], R, "state"), _mean(head.get("accuracy") or [], R, "state")
        t = _mean(head.get("accuracy") or [], R, "torch")
        if not h <= 1.25 * b:
            bad.append(f"r{R}: head mean error {h:.3e} > 1.25 x base {b:.3e}")
        if not h <= t:
            bad.append(f"r{R}: head mean error {h:.3e} above rocBLAS {t:.3e}")
    # The new path must not be slower than the old one where the head takes it (in-process ABBA at base).
    for R in ("64", "128"):
        for M in (1, 4, 8):
            d = (base.get("timing_ms") or {}).get(f"r{R}_m{M}") or {}
            if d.get("state") and d.get("reduce"):
                spread = (max(d["state"]) - min(d["state"])) / median(d["state"])
                ratio = median(d["reduce"]) / median(d["state"])
                if ratio > 1 + max(0.01, spread):
                    bad.append(f"r{R} M={M}: reduce path {ratio:.3f}x the per-split path (spread {spread:.3f})")
    new = sorted(set(head.get("pytest_failed") or []) - set(base.get("pytest_failed") or []))
    if new:
        bad.append("newly failing tests: " + ", ".join(new))
    if bad:
        return True, "; ".join(bad + notes)
    return False, "head takes the reduce variant only at r64 / r128, error within base and rocBLAS, no slower path, no new test failures" + (("; " + "; ".join(notes)) if notes else "")
