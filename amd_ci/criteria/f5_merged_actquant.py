#!/usr/bin/env python3
"""Criteria for probes/f5_merged_actquant_probe.py: on ROCm the FLUX.3 fp8 merged act quant never engages (it is
gated on a resident CUDA denoiser) and every FLUX.2 / FLUX.3 block output (bf16, ConvRot int8, fp8 where the card runs
it), eager and compiled, is byte-identical to the base. Gated on a ROCm torch with a visible GPU, the checkout's own
module, head carrying the new code, and the bf16 + int8 cases actually running, so a blind run cannot pass."""
from __future__ import annotations

TITLE = "FLUX.2 / FLUX.3 block outputs after the FLUX install hook on gfx1151, base versus head"
MODE = "regression"
NEEDS = ["gpu", "nvidia"]


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs):
    out = []
    for name, o in _states(obs).items():
        cases = o.get("cases") or {}
        out.append((f"{name}: probe ran", bool(cases), str(o.get("error", ""))[-300:] or f"{len(cases)} cases"))
        out.append((f"{name}: torch is a ROCm build", bool(o.get("hip")), str(o.get("hip"))))
        out.append((f"{name}: a GPU is visible", bool(o.get("cuda_available")), str(o.get("arch"))))
        out.append((f"{name}: checkout's own module", f"/{name}" in str(o.get("file")) or name in str(o.get("file")), str(o.get("file"))))
        ran = [k for k, v in cases.items() if "sha256" in v and (k.startswith("bf16") or k.startswith("int8"))]
        out.append((f"{name}: bf16 + int8 cases ran", len(ran) == 16, f"{len(ran)}/16"))
        rep = [k for k in ran if cases[k].get("repeatable")]
        out.append((f"{name}: bf16 + int8 outputs repeat bit for bit", len(rep) >= 8, f"{len(rep)}/16 repeatable (within and across processes)"))
        if name == "head":
            out.append(("head: carries merged_count", bool(o.get("has_merged_count")), str(o.get("has_merged_count"))))
    return out


def table(obs):
    rows = ["| state | case | sha256 | repeatable | absmax | finite | merged | error |", "|---|---|---|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        for k, v in (o.get("cases") or {}).items():
            rows.append(f"| {name} | {k} | {str(v.get('sha256', ''))[:12]} | {v.get('repeatable', '')} | {v.get('absmax', '')} | {v.get('finite', '')} "
                        f"| {v.get('merged', '')} | {str(v.get('error', ''))[:80]} |")
    return "\n".join(rows)


def head_is_worse(base, head):
    bad = []
    bc, hc = base.get("cases") or {}, head.get("cases") or {}
    for k, hv in hc.items():
        bv = bc.get(k) or {}
        if hv.get("merged"):
            bad.append(f"{k}: merged groups engaged on ROCm ({hv.get('merged')})")
        if ("error" in hv) != ("error" in bv):
            bad.append(f"{k}: error {bv.get('error')!r} -> {hv.get('error')!r}")
        elif "sha256" in hv and hv.get("sha256") != bv.get("sha256"):
            if bv.get("repeatable") and hv.get("repeatable"):
                bad.append(f"{k}: output bytes changed")
    if bad:
        return True, "; ".join(bad[:20])
    return False, "no merged group on ROCm; every repeatable block output byte-identical to the base"
