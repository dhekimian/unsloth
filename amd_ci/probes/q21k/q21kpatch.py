#!/usr/bin/env python3
"""Arm-process switch for the q21k end-to-end arms (imported by q21k/arm.py before the Studio load).

Q21K_PATCH unset: nothing is changed (the ``main`` arm: the merged module keeps its ROCm gate, the kernel is off).
Q21K_PATCH='{"spec": {...}, "fusion": ["x", "s"], "work": DIR}': the ``kernel`` arm. In this process only, the
module's ``is_rocm_torch`` reads False (its three ROCm gates: ``install``, ``install_modules``, ``_impl``), its kernel
factory returns the q21kvar variant named by ``spec`` (``{"stock": true}`` = the merged source), and the RoPE fma
orientation is the one the per-op step found. Everything else is the shipped path: ``install`` from the patch registry,
``install_modules`` with the shipped ``verdict()`` bitwise device check and the F.rms_norm semantics probe, the
custom ops inside Studio's compiled region.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def apply(rec: dict) -> None:
    raw = os.environ.get("Q21K_PATCH") or ""
    rec["q21k_patch"] = raw or None
    if not raw:
        return
    cfg = json.loads(raw)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import q21kvar as V
    from core.inference import diffusion_qwenimage21_qkrope as M

    M.is_rocm_torch = lambda _t: False
    L = V.launcher(M.__file__, cfg["spec"], cfg["work"])
    M._kernel = lambda: L
    if cfg.get("fusion"):
        fusion = tuple(cfg["fusion"])
        M._fusion_for = lambda _d: fusion
    if cfg.get("rows"):
        M._ROWS = int(cfg["rows"])
    if cfg.get("warps"):
        M._WARPS = int(cfg["warps"])
    rec["q21k_patch_applied"] = {"module": M.__file__, "variant": V.name_of(cfg["spec"]), "fusion": cfg.get("fusion"),
                                 "rows": M._ROWS, "warps": M._WARPS}


def stats(rec: dict) -> None:
    m = sys.modules.get("core.inference.diffusion_qwenimage21_qkrope")
    if m is None:
        rec["qkrope"] = None
        return
    try:
        rec["qkrope"] = {**m.engagement_stats(), "marked": len(getattr(m, "_MARKED", []) or [])}
    except Exception as exc:  # noqa: BLE001
        rec["qkrope"] = {"error": repr(exc)[:300]}
