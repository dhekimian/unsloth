#!/usr/bin/env python3
"""Criteria (V24): UNSLOTH_PARALLEL=auto reads the ROCm topology and lets block swap stream on a discrete ROCm GPU.

Pairs with probes/v24_planner_probe.py.
  gates()             both states ran on ROCm with the planner cell and pytest; KFD topology was readable.
  base_shows_defect   the base refuses block swap on a discrete ROCm GPU ("needs an NVIDIA CUDA GPU") and has no
                      ROCm topology read (NVML cannot answer on ROCm, so it could never pick DDP + block swap).
  head_is_fixed       the head's gate allows a discrete ROCm GPU, still refuses the real APU (unified memory),
                      reads the real KFD topology (no XGMI on this one-GPU host: False), its planner tests pass,
                      and block swap streams on ROCm (offload_layers = 8 trains, losses close to offload 0).
"""
from __future__ import annotations

TITLE = "V24 ROCm topology read for UNSLOTH_PARALLEL=auto (DDP + block swap on PCIe AMD)"
MODE = "differential"
NEEDS: list[str] = ["rocm", "gpu", "multi_gpu", "multi_gpu_amd", "discrete_gpu", "exclusive_gpu"]


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        p = o.get("planner") or {}
        out.append((f"{name} planner cell ran on ROCm", bool(p.get("hip")) and not p.get("error"),
                    f"hip={p.get('hip')} error={p.get('error')}"))
        out.append((f"{name} KFD topology readable", bool(p.get("kfd_topology")),
                    f"{len(p.get('kfd_topology') or {})} nodes"))
        pt = o.get("pytest") or {}
        out.append((f"{name} pytest ran", pt.get("rc") in (0, 1),
                    f"rc={pt.get('rc')} passed={len(pt.get('passed', []))} failed={len(pt.get('failed', []))}"))
    return out


def base_shows_defect(base):
    p = base.get("planner") or {}
    why = str(p.get("discrete_why_forced_discrete") or "")
    return ("NVIDIA" in why and not p.get("has_xgmi_probe")), f"base gate on a discrete ROCm GPU: {why!r}"


def head_is_fixed(head):
    p = head.get("planner") or {}
    bad = []
    if p.get("discrete_why_forced_discrete") is not None:
        bad.append(f"discrete ROCm still refused: {p.get('discrete_why_forced_discrete')!r}")
    if "unified memory" not in str(p.get("discrete_why_real") or ""):
        bad.append(f"the APU is not refused as unified memory: {p.get('discrete_why_real')!r}")
    if p.get("xgmi_active") is not False:
        bad.append(f"_xgmi_active on this one-GPU host = {p.get('xgmi_active')!r}, expected False")
    pt = head.get("pytest") or {}
    if pt.get("failed") or not pt.get("passed"):
        bad.append(f"head planner tests: failed {pt.get('failed')}")
    bs = head.get("blockswap") or {}
    b0, b8 = bs.get("0") or {}, bs.get("8") or {}
    if b0.get("error") or b8.get("error") or not b0.get("losses") or not b8.get("losses"):
        bad.append(f"block swap cells: {b0.get('error')} / {b8.get('error')}")
    else:
        if not (b8.get("gpu_params") or 0) < (b0.get("gpu_params") or 0):
            bad.append(f"offload_layers = 8 kept every parameter on the GPU ({b8.get('gpu_params')} vs {b0.get('gpu_params')})")
        d = max(abs(x - y) for x, y in zip(b0["losses"], b8["losses"]))
        if d > 0.05:
            bad.append(f"block swap losses differ from the resident run by {d:.4f}")
    return (not bad), "; ".join(bad) or "discrete ROCm allowed, APU refused, KFD read, block swap trains on ROCm"


def table(obs):
    rows = []
    for name in ("base", "head"):
        p = (obs.get(name) or {}).get("planner") or {}
        rows.append(f"- {name}: nvlink={p.get('nvlink_active')!r} xgmi={p.get('xgmi_active')!r} "
                    f"gpu_link={p.get('gpu_link')!r} gate(discrete)={p.get('discrete_why_forced_discrete')!r} "
                    f"gate(real)={p.get('discrete_why_real')!r} integrated={p.get('is_integrated')}")
    p = (obs.get("head") or {}).get("planner") or {}
    rows.append(f"- KFD topology (head read): `{p.get('kfd_topology')}`")
    for n, b in ((obs.get("head") or {}).get("blockswap") or {}).items():
        rows.append(f"- block swap offload_layers={n}: losses={[round(x, 4) for x in b.get('losses') or []]} "
                    f"host_params={b.get('host_params')} gpu_params={b.get('gpu_params')} error={b.get('error')} "
                    f"lines={b.get('offload_lines')[:3] if b.get('offload_lines') else None}")
    for name in ("base", "head"):
        pt = (obs.get(name) or {}).get("pytest") or {}
        rows.append(f"- {name} pytest: passed {len(pt.get('passed', []))}, failed {pt.get('failed')}")
    return "\n".join(rows)
