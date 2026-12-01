#!/usr/bin/env python3
"""Criteria for probes/lora_addmm_probe.py: the head's LoRA forward on gfx1151 is no less accurate, no slower and
no less often on the fused path than the base's. Gated on a ROCm GPU, a finished render and adapters that visibly
move the image, or an inert LoRA would compare equal everywhere."""

from __future__ import annotations

TITLE = "Diffusion LoRA addmm epilogue on gfx1151, base versus head (stack check + FLUX.2 klein 4B render)"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
SLOWER = 1.10
DEN_FLOOR = 0.02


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
        moved = [cfg.get(c, {}).get("den_vs_no_lora") for c in ("k1_float", "k2_pinned")]
        out.append((f"{name}: adapters move the denoiser output", all(m is not None and m > 1e-3 for m in moved),
                    f"rel change vs no LoRA {moved}"))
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
            p = row.get("peft") or {}
            rows.append(f"| {name} | klein {c} | {d.get('calls')} | den vs PEFT {row.get('den_epilogue_vs_peft', '')} "
                        f"(A/A {d.get('den_aa')}) | | {_med(d.get('s'))} (PEFT {_med(p.get('s'))}) "
                        f"| {row.get('psnr_epilogue_vs_peft', '')} (A/A {d.get('psnr_aa')}, PEFT A/A {p.get('psnr_aa')}) |")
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
        if c == "none":
            continue
        if (d.get("calls") or [0])[0] == 0:
            bad.append(f"klein {c} never took the fused path")
        # one bf16 denoiser forward, fused vs PEFT on the same inputs: chaos-free, unlike a 4-step image
        err = row.get("den_epilogue_vs_peft")
        bound = max(DEN_FLOOR, 2 * ((bcfg.get(c) or {}).get("den_epilogue_vs_peft") or 0))
        if err is None or err > bound:
            bad.append(f"klein {c} denoiser rel diff vs PEFT {err} > {bound:.4f}")
        hp = _med((row.get("peft") or {}).get("s"))
        hd = _med(d.get("s"))
        if hp and hd and hd > hp * SLOWER:
            bad.append(f"klein {c} fused {hd:.3f}s vs PEFT {hp:.3f}s in the same state")
    if bad:
        return True, "; ".join(bad)
    return False, "head fused every LoRA layer, matched PEFT within tolerance and was not slower than PEFT"
