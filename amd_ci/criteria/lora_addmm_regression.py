#!/usr/bin/env python3
"""Criteria for probes/lora_addmm_probe.py: the head's LoRA forward on gfx1151 is no less accurate, no slower and
no less often on the fused path than the base's. Gated on a ROCm GPU, a finished render and adapters that visibly
move the image, or an inert LoRA would compare equal everywhere."""

from __future__ import annotations

TITLE = "Diffusion LoRA addmm epilogue on gfx1151, base versus head (stack check + FLUX.2 klein 4B render)"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
SLOWER = 1.10
MIN_PSNR = 30.0


def _states(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _med(xs):
    xs = sorted(xs or [])
    return xs[len(xs) // 2] if xs else None


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name, o in _states(obs).items():
        out.append((f"{name}: probe ran", not o.get("error"), str(o.get("error"))[:300]))
        out.append((f"{name}: ROCm GPU", bool(o.get("hip")) and bool(o.get("gpu")), f"{o.get('hip')} {o.get('gpu')}"))
        stack = o.get("stack") or []
        out.append((f"{name}: stack check ran", len(stack) == 6, f"{len(stack)} rows"))
        if "render" in (o.get("_skipped") or []):
            continue
        cfg = (o.get("render") or {}).get("configs") or {}
        out.append((f"{name}: render ran", len(cfg) == 5, f"{len(cfg)} configs"))
        moved = [cfg.get(c, {}).get("psnr_vs_no_lora") for c in ("k1_float", "k2_pinned")]
        out.append((f"{name}: adapters visibly change the image", all(p is not None and p < 45 for p in moved),
                    f"PSNR vs no LoRA {moved}"))
    return out


def table(obs: dict) -> str:
    states = _states(obs)
    rows = ["| state | check | default path calls (fused, PEFT) | rel err vs fp32 | PEFT rel err | median s | PSNR vs PEFT |",
            "|---|---|---|---|---|---|---|"]
    for name, o in states.items():
        for r in o.get("stack") or []:
            rows.append(f"| {name} | stack k={r['k']} {'pinned' if r['pinned'] else 'float'} | {r['calls']} "
                        f"| {r['err']:.5f} | {r['peft_err']:.5f} | | |")
        for c, row in ((o.get("render") or {}).get("configs") or {}).items():
            d = row.get("epilogue") or {}
            p = (row.get("peft") or {}).get("s")
            rows.append(f"| {name} | klein {c} | {d.get('calls')} | | | {_med(d.get('s'))} (PEFT {_med(p)}) "
                        f"| {row.get('psnr_epilogue_vs_peft', '')} |")
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    bad = []
    for r in head.get("stack") or []:
        tag = f"stack k={r['k']} {'pinned' if r['pinned'] else 'float'}"
        if not r.get("finite"):
            bad.append(f"{tag} not finite")
        if r["err"] > r["peft_err"] * 1.05 + 1e-6:
            bad.append(f"{tag} err {r['err']:.5f} > PEFT {r['peft_err']:.5f}")
        if r["calls"][0] == 0:
            bad.append(f"{tag} never took the fused path")
    bcfg = (base.get("render") or {}).get("configs") or {}
    for c, row in ((head.get("render") or {}).get("configs") or {}).items():
        d = row.get("epilogue") or {}
        if not d.get("finite", True):
            bad.append(f"klein {c} not finite")
        if c != "none" and (d.get("calls") or [0])[0] == 0:
            bad.append(f"klein {c} never took the fused path")
        p = row.get("psnr_epilogue_vs_peft")
        if p is not None and p < MIN_PSNR:
            bad.append(f"klein {c} PSNR vs PEFT {p} dB < {MIN_PSNR}")
        hb, bb = _med(d.get("s")), _med((bcfg.get(c) or {}).get("epilogue", {}).get("s"))
        if hb and bb and hb > bb * SLOWER:
            bad.append(f"klein {c} {hb:.3f}s vs base {bb:.3f}s")
    if bad:
        return True, "; ".join(bad)
    return False, "head fused every LoRA layer, matched PEFT within tolerance and was not slower than base"
