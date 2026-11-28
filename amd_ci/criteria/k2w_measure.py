#!/usr/bin/env python3
"""Criteria for probes/k2w_probe.py: Windows gfx1151 Krea-2-Turbo 1024^2 8 steps, arms A (main Auto), B (main eager),
C (B + contiguous SDPA q/k/v), D (head Auto). Measured on the head state only; arms pick their tree themselves.
Gates prove each arm rendered on gfx1151 / Windows with the speed mode it was meant to have; the table carries the
numbers and the pre-registered kill line (B and C both < 15% faster than A per step = kill). LPIPS is scored offline
from the uploaded PNGs."""
from __future__ import annotations

import statistics as st

TITLE = "gfx1151 Windows round 13: Krea-2 Auto vs eager (carbon2#2 / N26-13)"
MODE = "regression"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "windows"]
KILL = 1.15


def _rows(h):
    return [r for r in (h.get("krea") or []) if isinstance(r, dict)]


def _sps(r):
    return [x.get("s_per_step") for x in (r.get("renders") or []) if isinstance(x.get("s_per_step"), (int, float))]


def _by_arm(h):
    """Per arm s/step; A splits into A_off (renders still at speed off) and A_comp (compiled renders after the one
    that engaged the deferred compile, which carries the compile time)."""
    out: dict = {}
    for r in _rows(h):
        arm = r.get("arm")
        if arm != "A":
            out.setdefault(arm, []).extend(_sps(r))
            continue
        seen_compiled = False
        for x in r.get("renders") or []:
            v = x.get("s_per_step")
            if not isinstance(v, (int, float)):
                continue
            if x.get("speed_mode") == "off":
                out.setdefault("A_off", []).append(v)
            elif seen_compiled:
                out.setdefault("A_comp", []).append(v)
            else:
                seen_compiled = True
                out.setdefault("A_engage", []).append(v)
    return out


def _med(xs):
    return st.median(xs) if xs else None


def gates(obs: dict) -> list:
    h = obs.get("head") or {}
    env = h.get("env") or {}
    arch = str(env.get("arch") or "")
    out = [("gfx1151", arch.startswith("gfx1151"), arch), ("platform", env.get("platform") in ("win32", "linux"), env.get("platform"))]
    for it in [x for x in ((h.get("args") or {}).get("items") or "").split(",") if x]:
        if h.get(f"{it}_error"):
            out.append((f"{it} no exception", False, str(h[f"{it}_error"])[-300:]))
    rows = _rows(h)
    out.append(("arms ran", len(rows) >= 4, f"{len(rows)} arm processes"))
    for r in rows:
        ok = r.get("verdict") == "ok" and len(_sps(r)) >= 3
        out.append((f"{r.get('tag')} rendered 3 timed", ok, f"verdict {r.get('verdict')} {str(r.get('error'))[:200]}"))
        sm = (r.get("status") or {}).get("speed_mode")
        if r.get("arm") in ("B", "C", "F"):
            out.append((f"{r.get('tag')} speed eager", sm == "eager", f"speed_mode {sm}"))
        if r.get("arm") == "E":
            out.append((f"{r.get('tag')} speed off", sm == "off", f"speed_mode {sm}"))
        if r.get("arm") == "C":
            made = sum(((x.get("sdpa") or {}).get("made_contig") or 0) for x in r.get("renders") or [])
            calls = sum(((x.get("sdpa") or {}).get("calls") or 0) for x in r.get("renders") or [])
            out.append((f"{r.get('tag')} SDPA path reached", calls > 0, f"sdpa calls {calls}, made contiguous {made}"))
    return out


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only (head state; arms differ by load args / tree, numbers in the table)"


def table(obs: dict) -> str:
    h = obs.get("head") or {}
    L = [f"env {h.get('env')}", f"smoke {h.get('wsmoke')}", f"item seconds {h.get('item_s')}", ""]
    L.append("| tag | arm | speed_mode | offload | s/step (timed) | load s | levers (pitch padded / tunableop active / "
             "miopen active) | sdpa calls/strided/contig | diag |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in _rows(h):
        stt = r.get("status") or {}
        rend = r.get("renders") or []
        lv = (rend[-1].get("levers") if rend else None) or {}
        sd = [x.get("sdpa") or {} for x in rend]
        d = r.get("k2w_diag") or {}
        L.append(f"| {r.get('tag')} | {r.get('arm')} | {stt.get('speed_mode')} -> "
                 f"{[x.get('speed_mode') for x in rend]} | {stt.get('offload_policy')} | {_sps(r)} | {r.get('load_s')} | "
                 f"{(lv.get('weight_pitch') or {}).get('padded')} / {lv.get('tunableop_active')} / "
                 f"{(lv.get('miopen_db') or {}).get('active')} | "
                 f"{sum(x.get('calls') or 0 for x in sd)}/{sum(x.get('strided') or 0 for x in sd)}/"
                 f"{sum(x.get('made_contig') or 0 for x in sd)} | "
                 f"eligible={d.get('compile_eligible_noprobe')} rt={d.get('torch_compile_runtime_available')} "
                 f"triton={str(d.get('triton_import'))[:60]} crt={d.get('crt_headers_reachable')} "
                 f"auto_eager={d.get('rocm_auto_eager')} |")
    by = _by_arm(h)
    L.append("")
    for ref in ("A_off", "A_comp"):
        a = _med(by.get(ref) or [])
        for arm in ("A_off", "A_engage", "A_comp", "B", "C", "D", "E", "F"):
            xs = by.get(arm) or []
            m = _med(xs)
            spread = (max(xs) - min(xs)) / m if xs and m else None
            speed = (a / m) if a and m else None
            L.append(f"vs {ref}: arm {arm}: n {len(xs)} median s/step {m and round(m, 3)} spread "
                     f"{spread and round(spread, 3)} speedup {speed and round(speed, 3)}")
        e, f = _med(by.get("E") or []), _med(by.get("F") or [])
        if e and f:
            L.append(f"patch (no-compile load): E off {round(e, 3)} -> F eager {round(f, 3)} s/step = {round(e / f, 3)}x")
        b, c = _med(by.get("B") or []), _med(by.get("C") or [])
        if a and (b or c):
            best = max((a / b) if b else 0, (a / c) if c else 0)
            L.append(f"VERDICT carbon2#2 vs {ref}: {'KILL' if best < KILL else 'KEEP'} (best of B/C {round(best, 3)}x; "
                     f"kill line {KILL}x)")
        else:
            L.append(f"VERDICT carbon2#2 vs {ref}: INCONCLUSIVE (missing timings)")
    return "\n".join(f"- {x}" if x and not x.startswith(("-", "|")) else x for x in L)
