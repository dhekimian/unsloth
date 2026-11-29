#!/usr/bin/env python3
"""D15-P1 diagnostic (regression mode, never judges a PR): TunableOp-tuned GEMM picks vs the default rocBLAS route
for Core bf16 LoRA training on gfx1151. Both arms run inside the head state (unsloth main + zoo main); base is
recorded and skipped. Gates: ROCm gfx1151, a recorded signature list, a tuned table, every timing process finished,
the tuned processes really ran with TunableOp on and the table loaded, and the table was never rewritten."""
from __future__ import annotations

TITLE = "D15-P1: TunableOp headroom over rocBLAS for Core LoRA training GEMMs (gfx1151)"
MODE = "regression"
NEEDS = ["rocm", "gpu", "exclusive_gpu", "windows", "nvidia", "multi_gpu"]


def _med(xs):
    xs = sorted(xs)
    n = len(xs)
    return None if not n else (xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2]))


def summarise(M):
    t = M.get("time") or []
    base = [r["median_step_s"] for r in t if r.get("arm") == "base" and r.get("median_step_s")]
    tuned = [r["median_step_s"] for r in t if r.get("arm") == "tuned" and r.get("median_step_s")]
    s = {"n_base": len(base), "n_tuned": len(tuned)}
    if base:
        mb = _med(base)
        s.update(base_med = mb, base_spread = (max(base) - min(base)) / mb)
    if tuned:
        mt = _med(tuned)
        s.update(tuned_med = mt, tuned_spread = (max(tuned) - min(tuned)) / mt)
    if base and tuned:
        s["gain"] = s["base_med"] / s["tuned_med"] - 1
    return s


def gates(obs):
    h = obs.get("head") or {}
    out = []
    models = h.get("models") or {}
    out.append(("head built its environment", not (h.get("env") or {}).get("error"), str((h.get("env") or {}).get("error"))[:300]))
    out.append(("models present", bool(models), ",".join(models)))
    for name, M in models.items():
        rec = M.get("record") or {}
        v = rec.get("versions") or {}
        out.append((f"{name}: ran on ROCm gfx1151", bool(v.get("hip")) and str(v.get("arch", "")).startswith("gfx1151"),
                    f"torch {v.get('torch')} hip {v.get('hip')} arch {v.get('arch')}"))
        out.append((f"{name}: signatures recorded", (M.get("n_untuned_lines") or 0) > 0, str(M.get("n_untuned_lines"))))
        tu = M.get("tune") or {}
        out.append((f"{name}: tuned table", (tu.get("n_results") or 0) > 0, f"{tu.get('n_results')} results, rc {tu.get('rc')}"))
        t = M.get("time") or []
        done = [r for r in t if r.get("median_step_s")]
        out.append((f"{name}: every timing process finished", bool(t) and len(done) == len(t), f"{len(done)}/{len(t)}"))
        eng = [r for r in t if r.get("arm") in ("tuned", "tuned@off")]
        ok = bool(eng) and all((r.get("tunable") or {}).get("enabled") and not (r.get("tunable") or {}).get("tuning")
                               and (r.get("tunable") or {}).get("n_results", 0) > 0 for r in eng)
        out.append((f"{name}: tuned arm engaged (TunableOp on, tuning off, table loaded)", ok,
                    "; ".join(f"n_results={(r.get('tunable') or {}).get('n_results')}" for r in eng)))
        pt = M.get("prof_tuned") or {}
        bf16_miss = [x for x in pt.get("missed_sigs") or [] if "_BFloat16_" in x]
        # Run 46305532458: 3 rank-16 sub-matrix (ldc 32 / 48) signatures miss after offline tuning; recorded, not gated.
        out.append((f"{name}: prof_tuned loaded the table", (pt.get("tunable") or {}).get("n_results", 0) > 0,
                    f"{len(bf16_miss)} bf16 missed, {len(pt.get('missed_sigs') or [])} total"))
        bas = [r for r in t if r.get("arm") in ("base", "base@off")]
        out.append((f"{name}: default arm without TunableOp", bool(bas) and not any((r.get("tunable") or {}).get("enabled") for r in bas),
                    str([(r.get("tunable") or {}).get("enabled") for r in bas])))
        out.append((f"{name}: table never rewritten", M.get("table_unchanged") is True, str(M.get("table_sha256"))[:16]))
    return out


def table(obs):
    h = obs.get("head") or {}
    rows = ["| model | base runs | base median s/step | A/A spread | tuned runs | tuned median s/step | gain | GEMM share (default) |",
            "|---|---|---|---|---|---|---|---|"]
    for name, M in (h.get("models") or {}).items():
        s = summarise(M)
        pd = M.get("prof_default") or {}
        rows.append(f"| {name} | {s.get('n_base')} | {s.get('base_med')} | {s.get('base_spread')} | {s.get('n_tuned')} | "
                    f"{s.get('tuned_med')} | {s.get('gain')} | kernel {pd.get('gemm_kernel_share')} / op {pd.get('gemm_op_share')} |")
    return "\n".join(rows)


def head_is_worse(base, head):
    parts = []
    for name, M in (head.get("models") or {}).items():
        s = summarise(M)
        if s.get("gain") is not None:
            parts.append(f"{name}: tuned {s['gain'] * 100:+.2f}% vs A/A spread {s['base_spread'] * 100:.2f}%")
    return False, "diagnostic only, no PR judged; " + "; ".join(parts)
