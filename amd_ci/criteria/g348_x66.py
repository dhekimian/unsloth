#!/usr/bin/env python3
"""Criteria G348 X66: Triton expert-bank transpose on gfx1151. Every arm runs at the head state (probe docstring)."""
from __future__ import annotations

import statistics

TITLE = "X66: Triton transpose of input-major expert banks, unsloth_triton MoE on gfx1151"
MODE = "regression"
NEEDS = ["rocm", "gpu", "nvidia", "windows"]


def _arms(obs):
    return ((obs.get("head") or {}).get("arms")) or {}


def _group(obs, prefix):
    return [r for n, r in _arms(obs).items() if n.startswith(prefix)]


def gates(obs):
    out = []
    for n, r in _arms(obs).items():
        out.append((f"{n} finished on gfx1151", r.get("stage") == "done" and "gfx1151" in str((r.get("env") or {}).get("arch")),
                    str(r.get("error") or r.get("log_tail", ""))[-400:]))
    for r in _group(obs, "A"):
        out.append(("base arm has no helper (the ATen copy runs)", r.get("has_helper") is False, str(r.get("env"))[:200]))
    for r in _group(obs, "B"):
        st = r.get("e2e_stats") or {}
        out.append(("head arm: Triton transpose engaged in e2e", (st.get("triton") or 0) > 0 and (st.get("torch") or 0) == 0, str(st)))
    for r in _group(obs, "K"):
        st = r.get("e2e_stats") or {}
        out.append(("kill switch arm: Triton transpose not engaged", (st.get("triton") or 0) == 0 and (st.get("torch") or 0) > 0, str(st)))
    stages = (obs.get("head") or {}).get("gate_stages") or {}
    for tag in ("real", "kernel"):
        g = stages.get(tag) or {}
        out.append((f"gate {tag} on gfx1151 PASS (fp64 oracle / bitwise / int64 / compile)", g.get("verdict") == "PASS",
                    str(g.get("fail") or g.get("error"))[:300]))
    p = (obs.get("head") or {}).get("pytest") or {}
    out.append(("unit tests on gfx1151 pass", p.get("rc") == 0, str(p.get("log_tail", ""))[-300:]))
    return out


def _med(rs, f):
    v = [f(r) for r in rs]
    v = [x for x in v if x is not None]
    return (statistics.median(v), min(v), max(v)) if v else (None, None, None)


def table(obs):
    rows = []
    for n, r in _arms(obs).items():
        rows.append(f"### {n} ({r.get('state')}, env {r.get('extra_env')}) backend={r.get('moe_backend')}")
        for T, d in (r.get("block") or {}).items():
            c, f, fb = (d[k]["median_ms"] for k in ("copies", "fwd", "fwdbwd"))
            rows.append(f"T={T}: copies {c:.3f} ms, fwd {f:.3f} ms, fwd+bwd {fb:.3f} ms, fwd+bwd+fwd {fb + f:.3f} ms, "
                        f"2x copies share {100 * 2 * c / (fb + f):.1f}%; profiled copy-like {d.get('profile_copy_like_ms')} of "
                        f"{d.get('profile_total_ms')} ms; fwd_sum {d.get('fwd_sum')}")
        e = r.get("e2e") or {}
        rows.append(f"e2e median step {e.get('median_step_s')} s, steps {e.get('step_s')}, losses {e.get('losses')}, "
                    f"grad norms {e.get('grad_norms')}, expert LoRA grad norms {e.get('expert_lora_grad_norms')}, "
                    f"stats {r.get('e2e_stats')}, peak {e.get('peak_gib')} GiB")
        if r.get("sweep"):
            rows.append(f"sweep: `{r.get('sweep')}`")
    for tag, g in ((obs.get("head") or {}).get("gate_stages") or {}).items():
        rows.append(f"gate {tag}: verdict {g.get('verdict')} fail {g.get('fail')} error {str(g.get('error'))[:200]}")
    return "\n".join(rows)


def head_is_worse(base, head):
    arms = head.get("arms") or {}
    A = [r for n, r in arms.items() if n.startswith("A")]
    B = [r for n, r in arms.items() if n.startswith("B")]
    if not A or not B:
        return True, "arms missing"
    def dev(rs, key):
        ref = (A[0].get("e2e") or {}).get(key) or []
        out = 0.0
        for r in rs:
            v = (r.get("e2e") or {}).get(key) or []
            if len(v) != len(ref):
                return float("inf")
            out = max(out, max((abs(x - y) for x, y in zip(v, ref)), default = 0.0))
        return out
    for key in ("losses", "grad_norms", "expert_lora_grad_norms"):
        aa, ab = dev(A[1:], key), dev(B, key)
        if ab > 2 * aa + 1e-6:
            return True, f"{key}: head deviates {ab} from A1, A/A spread {aa}"
    sa = _med(A, lambda r: (r.get("e2e") or {}).get("median_step_s"))
    sb = _med(B, lambda r: (r.get("e2e") or {}).get("median_step_s"))
    if sa[0] is None or sb[0] is None:
        return True, "no step times"
    gain = 1 - sb[0] / sa[0]
    return gain < 0.05, f"e2e step base {sa} head {sb}: {100 * gain:.1f}% faster (ship bar 5%)"
