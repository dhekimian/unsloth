#!/usr/bin/env python3
"""Criteria for probes/h3_patch_embed_timing_probe.py (PR 20269).

Defect (base): the MiniMax-H3 modular video loader never installs the patch-embed matmul, so H3's Qwen3-VL vision
patch embed runs the stock Conv3d, whose cold MIOpen first call at 16384+ patches is slow (>= 5 s) or fails.
Fixed (head): the loader calls the installer before placement, and on every hooked / unhooked variant the matmul
runs (engaged, no stock conv3d), the first call is fast (< 2 s), nothing crashes, and it matches a CPU fp32 conv.
The `stock` case is the same code in both states (cold-MIOpen control, an A/A pair across the states)."""
from __future__ import annotations

TITLE = "gfx1151 WINDOWS (r14b, base = #20269 merge base, head = main): MiniMax-H3 Qwen3-VL patch embed (Conv3d 3->1152, k=s=(2,16,16), fp32), cold MIOpen, base vs head"
MODE = "differential"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "discrete_gpu", "windows"]
# Windows run: modular (the loader route) + leaf_then_install (the hook-owned forward branch) + stock (cold-MIOpen
# control), 16384 patches only, to bound the cold base calls (Linux: 460 s each).
FIXED_CASES = ("modular", "leaf_then_install")
SLOW_S = 5.0
FAST_S = 2.0


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_") and isinstance(v, dict)}


def _big(o):
    return [s for s in (o.get("sizes") or []) if int(s) >= 16384]


def _row(case, n):
    return ((case or {}).get("sizes") or {}).get(str(n)) or {}


def _crashed(case, row):
    return bool(row.get("error")) or case.get("timed_out") or (case.get("rc") not in (0, None)) or (
        "first_s" not in row)


def gates(obs):
    out = []
    for name, o in _states(obs).items():
        cases = o.get("cases") or {}
        st = cases.get("stock") or {}
        out.append((f"{name}: every case ran", all(c in cases for c in FIXED_CASES + ("stock",)), ",".join(cases)))
        out.append((f"{name}: torch is a ROCm build", bool(st.get("hip")), str(st.get("hip"))))
        out.append((f"{name}: a GPU is visible", bool(st.get("cuda_available")), str(st.get("arch"))))
        out.append((f"{name}: gfx1151", "gfx1151" in str(st.get("arch")), str(st.get("arch"))))
        out.append((f"{name}: checkout's own module", any(f"{sep}{name}{sep}" in str(st.get("file")) for sep in ("/", "\\")),
                    str(st.get("file"))))
        out.append((f"{name}: 16384+ patches measured", bool(_big(o)), str(o.get("sizes"))))
        out.append((f"{name}: modular loader found in video.py", bool((o.get("route") or {}).get("loader_found")),
                    str((o.get("route") or {}).get("video_py"))))
        for c in ("leaf_then_install",):
            hb = (cases.get(c) or {}).get("hooked_before_install")
            out.append((f"{name}: {c}: hook owned forward before install", hb is True, str(hb)))
        if name == "head":
            out.append(("head: carries the hook branch", bool(st.get("has_hook_branch")), str(st.get("has_hook_branch"))))
    return out


def table(obs):
    head_lines = []
    rows = ["| state | case | installed | patches | linear | conv3d | first call s | steady ms | max abs diff | rc / error |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        r = o.get("route") or {}
        head_lines.append(f"- {name}: modular loader calls installer = {r.get('calls_installer')} (lines "
                       f"{r.get('install_lines')}), before placement = {r.get('installer_before_placement')} "
                       f"(offload lines {r.get('offload_lines')}, pipe.to lines {r.get('pipe_to_lines')})")
        for cname, c in (o.get("cases") or {}).items():
            for n in o.get("sizes") or []:
                row = _row(c, n)
                fs = row.get("first_s")
                sm = row.get("steady_ms")
                d = row.get("max_abs_diff")
                err = row.get("error") or c.get("error") or ("TIMEOUT" if c.get("timed_out") else "")
                rows.append(f"| {name} | {cname} | {c.get('installed')} | {n} | {row.get('first_linear')} | "
                            f"{row.get('first_conv3d')} | {'' if fs is None else f'{fs:.3f}'} | "
                            f"{'' if sm is None else f'{sm:.3f}'} | {'' if d is None else f'{d:.2e}'} | "
                            f"{c.get('rc')} {str(err)[:160]} |")
    return "\n".join(head_lines + [""] + rows)


def base_shows_defect(base):
    cases = base.get("cases") or {}
    m = cases.get("modular") or {}
    why = []
    for n in _big(base):
        row = _row(m, n)
        engaged = (row.get("first_linear") or 0) > 0
        slow_or_dead = _crashed(m, row) or (row.get("first_s") or 0) >= SLOW_S
        if engaged or not slow_or_dead:
            return False, (f"modular @ {n}: linear={row.get('first_linear')} first_s={row.get('first_s')} "
                           f"error={row.get('error')}: the base modular route was fast or engaged, no defect")
        why.append(f"modular @ {n}: stock conv3d, first_s={row.get('first_s')} error={str(row.get('error'))[:80]}")
    if not why:
        return False, "no 16384+ size measured"
    return True, "; ".join(why)


def head_is_fixed(head):
    bad = []
    r = head.get("route") or {}
    if not r.get("installer_before_placement"):
        bad.append("modular loader does not call the installer before placement")
    cases = head.get("cases") or {}
    for cname in FIXED_CASES:
        c = cases.get(cname) or {}
        if not c.get("installed"):
            bad.append(f"{cname}: installed={c.get('installed')}")
        for n in head.get("sizes") or []:
            row = _row(c, n)
            if _crashed(c, row):
                bad.append(f"{cname}@{n}: crashed/errored rc={c.get('rc')} {str(row.get('error') or c.get('error'))[:120]}")
                continue
            if not row.get("first_linear") or row.get("first_conv3d"):
                bad.append(f"{cname}@{n}: linear={row.get('first_linear')} conv3d={row.get('first_conv3d')}")
            if row["first_s"] >= FAST_S:
                bad.append(f"{cname}@{n}: first call {row['first_s']:.2f} s")
            tol = 1e-3 * max(1.0, float(row.get("ref_max_abs") or 1.0))
            if row.get("max_abs_diff") is None or row["max_abs_diff"] > tol:
                bad.append(f"{cname}@{n}: max abs diff {row.get('max_abs_diff')} > {tol:.1e}")
    if bad:
        return False, "; ".join(bad[:20])
    return True, "every modular / hooked case engaged the matmul, fast first call, matches CPU fp32"
