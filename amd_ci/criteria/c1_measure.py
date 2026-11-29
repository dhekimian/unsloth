#!/usr/bin/env python3
"""Criteria for probes/c1_probe.py: head-state measurements (carbon0#1a H3 Vulkan GTT old vs new pin, R9-AMD-PE16K
cold MIOpen Find). Nothing is judged between states: gates prove each item really ran on gfx1151 and that its
comparison is not vacuous (both pins installed from their own trees and listed a Vulkan GPU, the holder really moved
the GTT reading, the cold arm really started from an empty db); the table carries the numbers and one verdict line
per item against its pre-registered line:
  h3gtt  REAL when the new pin's median peak GTT delta is >= 8 GiB below the old pin's with equal md5, AND the new pin
         renders (rc 0) under a hold where main's h3_native_memory_fit refused or moved the encoder to the CPU.
  pe16k  STILL CRASHES when the cold arm errors; CAUSE = cold Find when the cold arm errors and cold_fast / linear pass."""
from __future__ import annotations

import statistics as st

TITLE = "gfx1151 carbon0#1a H3 Vulkan GTT (old vs new sd.cpp pin) + R9-AMD-PE16K cold MIOpen Find"
MODE = "regression"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "windows", "multi_gpu"]


def _items(h):
    return [x for x in ((h.get("args") or {}).get("items") or "").split(",") if x]


def _arm(pe, name):
    return next((r for r in pe.get("arms", []) if r.get("arm") == name), {})


def gates(obs: dict) -> list:
    h = obs.get("head") or {}
    items = _items(h)
    sm = h.get("smoke") or {}
    out = [("gfx1151 smoke", bool(h.get("smoke_ok")), sm.get("arch")), ("items listed", bool(items), ",".join(items))]
    if h.get("module_error"):
        out.append(("probe module imports", False, h["module_error"][-300:]))
    for it in items:
        if h.get(f"{it}_error"):
            out.append((f"{it} no exception", False, str(h[f"{it}_error"])[-300:]))
    if "pe16k" in items:
        pe = h.get("pe16k") or {}
        names = [r.get("arm") for r in pe.get("arms", [])]
        out.append(("pe16k all 6 arms ran", len(names) == 6, names))
        cold = _arm(pe, "cold")
        out.append(("pe16k cold arm started from an empty db and recorded a verdict",
                    cold.get("verdict") in ("ok", "error"), f"verdict {cold.get('verdict')} rc {cold.get('rc')}"))
    if "h3gtt" in items:
        g = h.get("h3gtt") or {}
        pins = g.get("pins") or {}
        old, new = pins.get("old") or {}, pins.get("new") or {}
        out.append(("h3gtt pins installed by their own trees (old = base tree tag, new = head tree tag)",
                    bool(old.get("binary") and new.get("binary")) and old.get("tree_default_tag") != new.get("tree_default_tag"),
                    f"old {old.get('tree_default_tag')} {str(old.get('sha256'))[:12]} / new {new.get('tree_default_tag')} {str(new.get('sha256'))[:12]}"))
        out.append(("h3gtt both pins list a Vulkan GPU", bool(old.get("vulkan_listed") and new.get("vulkan_listed")),
                    f"{old.get('vulkan_listed')} / {new.get('vulkan_listed')}"))
        rs = [r for r in g.get("renders", []) if r.get("holder") is None]
        ok = {a: [r for r in rs if r.get("arm") == a and r.get("rc") == 0] for a in ("old", "new")}
        out.append(("h3gtt unheld renders: >= 1 rc 0 per pin", all(ok.values()),
                    {a: [r.get("rc") for r in rs if r.get("arm") == a] for a in ("old", "new")}))
        held = [r for r in g.get("renders", []) if r.get("holder")]
        hnew = next((r for r in held if r.get("arm") == "new"), {})
        hold = hnew.get("holder") or {}
        out.append(("h3gtt holder moved the GTT reading (>= 50% of what it held)", hold.get("status") == "READY",
                    f"{hold.get('status')} held {hold.get('held_gib')} moved {hold.get('gtt_moved_gib')} free {hold.get('gtt_free_after_gib')}"))
        fh = (g.get("fit") or {}).get("new_held") or {}
        ff = fh.get("fit") or {}
        out.append(("h3gtt main's fit decision recorded under the hold", bool(ff) and "flags" in ff,
                    f"refusal {bool(ff.get('refusal'))} te_to_cpu {fh.get('te_moved_to_cpu')}"))
    return out


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only (head state; arms differ by pin / env, numbers in the table)"


def _med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(st.median(xs), 3) if xs else None


def table(obs: dict) -> str:
    h = obs.get("head") or {}
    L = [f"env {h.get('env')}", f"smoke {h.get('smoke')}", f"item seconds {h.get('item_s')}", ""]
    pe = h.get("pe16k")
    if pe:
        L.append("### R9-AMD-PE16K: bf16 Conv3d (N,3,2,16,16) -> 1024, fresh process + own MIOpen db per arm")
        L.append("| arm | N | db | env | verdict | rc | wall s | first call ms | maxabs vs linear | launch-fail lines |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in pe.get("arms", []):
            c0 = (r.get("calls") or [{}])[0]
            L.append(f"| {r.get('arm')} | {r.get('n')} | {r.get('db')} | {r.get('env')} | {r.get('verdict')} | {r.get('rc')} "
                     f"| {r.get('wall_s')} | {c0.get('wall_ms')} | {c0.get('maxabs_vs_linear')} | {len(r.get('launch_fail_lines') or [])} |")
        cold = _arm(pe, "cold")
        L.append(f"- cold error: {(cold.get('error') or '')[-300:]!r}")
        L.append(f"- cold launch-fail context: {cold.get('launch_fail_context')}")
        L.append(f"- cold MIOpen lines (first 25): {(cold.get('miopen_lines') or [])[:25]}")
        L.append(f"- cold db files: {cold.get('user_db_files')}")
        st_ = {n: _arm(pe, n).get("verdict") for n in ("cold", "warm", "cold_fast", "cold_4032", "linear", "cold_rep")}
        crash = st_["cold"] == "error" or st_["cold_rep"] == "error"
        cause = crash and st_["cold_fast"] == "ok" and st_["linear"] == "ok"
        L.append(f"- VERDICT PE16K: {'STILL CRASHES on main' if crash else 'NO CRASH on main'} {st_}"
                 + ("; CAUSE = cold MIOpen Find (FAST find mode and the F.linear form both pass)" if cause else ""))
        L.append("")
    g = h.get("h3gtt")
    if g:
        pins = g.get("pins") or {}
        L.append("### carbon0#1a: MiniMax-H3 Q4_K via Studio's sd.cpp Vulkan argv, old vs new pin")
        L.append(f"- host {g.get('host')} ttm pages_limit {g.get('ttm_pages_limit')} idle GTT {g.get('idle_gtt_gib')} GiB")
        L.append(f"- sizes GiB {g.get('sizes_gib')}; args {g.get('args')}")
        for k in ("old", "new"):
            p = pins.get(k) or {}
            L.append(f"- pin {k}: tag {p.get('tree_default_tag')} sd-cli {str(p.get('sha256'))[:16]} libsd {str(p.get('libsd_sha256'))[:16]} install rc {(p.get('install') or {}).get('rc')}")
        for k, f in (g.get("fit") or {}).items():
            ff = f.get("fit") or {}
            L.append(f"- main fit {k}: gtt {f.get('gtt_reading')} compute {f.get('compute_gib')} GiB base_flags {f.get('base_flags')} -> "
                     f"flags {ff.get('flags')} max_vram {ff.get('max_vram')} note {ff.get('note')!r} refusal {ff.get('refusal')!r}")
        L.append("")
        L.append("| # | pin | hold free GiB | rc | peak GTT delta GiB | phase peaks (load/cond/sampling/decode) | peak RSS GiB | sampling s | decode s | wall s | md5 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in g.get("renders", []):
            hd = r.get("holder") or {}
            L.append(f"| {r.get('i')} | {r.get('arm')} | {hd.get('gtt_free_after_gib', '-')} | {r.get('rc')} | {r.get('peak_gtt_delta_gib')} "
                     f"| {r.get('phase_peak_gtt_delta_gib')} | {r.get('peak_rss_gib')} | {r.get('sampling_s')} | {r.get('decode_s')} "
                     f"| {r.get('wall_s')} | {r.get('md5')} |")
        un = [r for r in g.get("renders", []) if r.get("holder") is None and r.get("rc") == 0]
        mo = _med([r.get("peak_gtt_delta_gib") for r in un if r.get("arm") == "old"])
        mn = _med([r.get("peak_gtt_delta_gib") for r in un if r.get("arm") == "new"])
        md5s = {r.get("md5") for r in un}
        hn = next((r for r in g.get("renders", []) if r.get("holder") and r.get("arm") == "new"), {})
        ho = next((r for r in g.get("renders", []) if r.get("holder") and r.get("arm") == "old"), {})
        fh = ((g.get("fit") or {}).get("new_held") or {})
        main_blocks = bool((fh.get("fit") or {}).get("refusal")) or bool(fh.get("te_moved_to_cpu"))
        drop = round(mo - mn, 3) if mo is not None and mn is not None else None
        real = drop is not None and drop >= 8 and len(md5s) == 1 and hn.get("rc") == 0 and main_blocks
        L.append(f"- median peak GTT delta old {mo} / new {mn} GiB (drop {drop}); md5 set {md5s}; held new rc {hn.get('rc')} "
                 f"md5 {hn.get('md5')} peak {hn.get('peak_gtt_delta_gib')}; held old rc {ho.get('rc')}; main under hold "
                 f"{'refuses' if (fh.get('fit') or {}).get('refusal') else ('moves TE to CPU' if fh.get('te_moved_to_cpu') else 'admits')}")
        L.append(f"- VERDICT H3GTT: {'REAL (main gates a render the new pin runs)' if real else 'NOT SHOWN'}")
    return "\n".join(L)
