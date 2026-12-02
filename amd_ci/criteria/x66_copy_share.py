#!/usr/bin/env python3
"""Criteria X66: copy share of the unsloth_triton MoE block on gfx1151 (measurement only, main at both states)."""
from __future__ import annotations

TITLE = "X66: input-major expert weight copy share, Qwen3-VL-30B-A3B MoE block on gfx1151"
MODE = "regression"
NEEDS = ["rocm", "gpu", "nvidia", "windows"]


def _runs(obs):
    return ((obs.get("head") or {}).get("runs")) or {}


def gates(obs):
    out = []
    for n in ("R1", "R2"):
        r = _runs(obs).get(n) or {}
        out.append((f"{n} finished on gfx1151", r.get("stage") == "done" and "gfx1151" in str((r.get("env") or {}).get("arch")),
                    str(r.get("error") or r.get("log_tail", ""))[-400:]))
    return out


def table(obs):
    rows = []
    for n, r in _runs(obs).items():
        rows.append(f"### {n} backend={r.get('moe_backend')} experts={r.get('experts')}")
        for T, d in (r.get("runs") or {}).items():
            c, f, fb = (d[k]["median_ms"] for k in ("copies", "fwd", "fwdbwd"))
            rows.append(f"T={T}: copies {c:.3f} ms, block fwd {f:.3f} ms, fwd+bwd {fb:.3f} ms; with a GC replay "
                        f"(fwd+bwd+fwd) {fb + f:.3f} ms of which 2x copies {2 * c:.3f} ms = {100 * 2 * c / (fb + f):.1f}%;"
                        f" profiled copy-like {d.get('profile_copy_like_ms')} of {d.get('profile_total_ms')} ms")
            rows.append(f"top kernels: `{d.get('profile_fwdbwd_top', [])[:8]}`")
    return "\n".join(rows)


def head_is_worse(base, head):
    return False, "measurement only"
