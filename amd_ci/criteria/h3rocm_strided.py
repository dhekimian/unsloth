#!/usr/bin/env python3
"""Criteria: MiniMax-H3-Image strided attention on gfx1151 (judges probes/h3rocm_strided_probe.py).

base_shows_defect: main's install_h3_image_speed on ROCm leaves the strided processors off (no h3_strided_attn lever,
zero strided modules).
head_is_fixed: the patched production path (UNSLOTH_H3_IMAGE_ROCM_STRIDED=_native_flash) engages the strided
processors on every attention module, AND at every size the F1 arm (strided, _native_flash) is at least 5% faster per
forward than main (median M) beyond the A/A noise (|M2/M - 1|), with output PSNR vs main >= 40 dB and finite.
"""

from __future__ import annotations

TITLE = "gfx1151: MiniMax-H3-Image strided attention processor vs main (timing, exclusive GPU)"
MODE = "differential"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "discrete_gpu", "windows", "multi_gpu"]
GAIN = 0.05
PSNR_MIN = 40.0


def _states(obs: dict) -> dict:
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def gates(obs: dict) -> list:
    st = _states(obs)
    out = [("runner is gfx1151 in every state", all(v.get("arch") == "gfx1151" for v in st.values()),
            str({k: v.get("arch") for k, v in st.items()})),
           ("probe ran without error", all(not v.get("error") for v in st.values()),
            str({k: (v.get("error") or "")[-300:] for k, v in st.items()}))]
    ok = all(v.get("arms") and all(set(("M", "M2", "F0", "F1")) <= set(r.get("median_s", {}))
                                    for r in v["arms"].values()) for v in st.values())
    out.append(("M, M2, F0, F1 timed at every size in every state", ok, ""))
    return out


def _gain(r: dict) -> float:
    m = r["median_s"]
    return 1 - m["F1"] / m["M"]


def _noise(r: dict) -> float:
    m = r["median_s"]
    return abs(m["M2"] / m["M"] - 1)


def table(obs: dict) -> str:
    rows = ["| state | size | seq | arm | median s/fwd | n | min..max | PSNR vs M dB | max abs |", "|---|---|---|---|---|---|---|---|---|"]
    for name, v in _states(obs).items():
        for size, r in (v.get("arms") or {}).items():
            for arm, ts in r.get("times", {}).items():
                q = r.get("quality", {}).get(arm, {})
                rows.append(f"| {name} | {size} | {r.get('seq')} | {arm} | {r['median_s'][arm]:.4f} | {len(ts)} | "
                            f"{min(ts):.4f}..{max(ts):.4f} | {q.get('psnr_db', float('nan')):.2f} | {q.get('max_abs', float('nan')):.4g} |")
            if all(k in r.get("median_s", {}) for k in ("M", "M2", "F1")):
                rows.append(f"| {name} | {size} | gain F1 vs M | {_gain(r):+.4f} | A/A {_noise(r):.4f} | | | | |")
        rows.append(f"| {name} | levers | main={v.get('main_levers')} patched={v.get('patched_levers')} "
                    f"strided={v.get('patched_strided_count')} qk_triton_ok={v.get('qk_rope_triton_ok')} | | | | | | |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    return (not base.get("error") and "h3_strided_attn" not in (base.get("main_levers") or [])
            and base.get("strided_count_after_main") == 0)


def head_is_fixed(head: dict) -> bool:
    if head.get("error") or "h3_strided_attn" not in (head.get("patched_levers") or []):
        return False
    if head.get("patched_strided_count") != head.get("attn_modules"):
        return False
    for r in (head.get("arms") or {}).values():
        q = r.get("quality", {}).get("F1", {})
        if not q.get("finite") or q.get("psnr_db", 0) < PSNR_MIN:
            return False
        if _gain(r) < GAIN + _noise(r):
            return False
    return bool(head.get("arms"))
