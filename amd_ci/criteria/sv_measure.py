#!/usr/bin/env python3
"""Criteria for probes/sv_probe.py (carbon2#1 step 0 on gfx1151): measurement only, head state (main tree + a
marker file). Gates prove the job ran on gfx1151, the comfy-kitchen HIP backend served the thenoise arm (no silent
fallback), and both resolutions were timed. The kill line (B >= 1.5x faster than A and PSNR(B vs A) >= 45 dB) is
tabulated here and judged in the report."""
from __future__ import annotations

TITLE = "gfx1151: FLUX.2 klein VAE decode, Studio main vs thenoise strip-fused (comfy-kitchen HIP), step 0"
MODE = "regression"
NEEDS = ["gpu", "rocm", "exclusive_gpu"]


def gates(obs: dict) -> list:
    h = obs.get("head") or {}
    arch = (h.get("env") or {}).get("arch") or ""
    items = [x for x in ((h.get("args") or {}).get("items") or "").split(",") if x]
    out = [("gfx1151", arch.startswith("gfx1151"), arch), ("items listed", bool(items), ",".join(items))]
    for it in items:
        if h.get(f"{it}_error"):
            out.append((f"{it} no exception", False, str(h[f"{it}_error"])[-300:]))
    if "smoke" in items:
        s = h.get("smoke") or {}
        out.append(("comfy-kitchen HIP backend available", bool(s.get("hip_available")), str(s.get("backends"))[:300]))
        out.append(("thenoise fused path available (fp16)", bool((s.get("info") or {}).get("fused_available")),
                    str(s.get("info"))))
    if "decode" in items:
        arm = (h.get("decode") or {}).get("arm") or {}
        out.append(("decode arm finished", arm.get("verdict") == "ok", str(arm.get("error"))[:300]))
        for res in ("1024", "2048"):
            row = (arm.get("res") or {}).get(res) or {}
            eng = row.get("engagement_one_decode") or {}
            out.append((f"{res}: timed A and B", bool(row.get("A")) and bool(row.get("B")), str(row.get("z_shape"))))
            out.append((f"{res}: fp16_conv3d served by HIP", int(eng.get("fp16_conv3d") or 0) > 0
                        and int(eng.get("backend:fp16_conv3d:hip") or 0) > 0, str(eng)[:300]))
    return out


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only (head state; Studio and thenoise arms in one process)"


def table(obs: dict) -> str:
    h = obs.get("head") or {}
    arm = (h.get("decode") or {}).get("arm") or {}
    lines = [f"- env {h.get('env')}", f"- vae {arm.get('vae_class')} {arm.get('vae_dtype')} status {arm.get('status_load')}",
             "", "| res | A Studio ms | A spread | A peak GiB | B thenoise ms | B spread | B peak GiB | A/B | PSNR B vs A | "
             "PSNR A vs fp32 | PSNR B vs fp32 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for res, row in sorted((arm.get("res") or {}).items()):
        A, B = row.get("A") or {}, row.get("B") or {}
        lines.append(f"| {res} | {A.get('median_ms')} | {A.get('spread')} | {A.get('peak_gib')} | {B.get('median_ms')} | "
                     f"{B.get('spread')} | {B.get('peak_gib')} | {row.get('speedup_A_over_B')} | {row.get('psnr_B_vs_A')} | "
                     f"{row.get('psnr_A_vs_fp32')} | {row.get('psnr_B_vs_fp32')} |")
    return "\n".join(lines)
