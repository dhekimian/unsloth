#!/usr/bin/env python3
"""Criteria: sd.cpp fork master vs master + upstream #2450, MiniMax-H3 Q4_K 864x480x124 --offload-to-cpu, gfx1151
Vulkan. Pairs with probes/sdcpp2450_probe.py; both states carry one shared measurement (base = before, head = after).

Gates (non-vacuity): both binaries built from the same tree, the guard is absent before and present after, both list
a Vulkan GPU, every scheduled render ran, and the after arm rendered at least twice.
base_shows_defect: the before arm pins the weights in GTT (peak GTT rise over its own baseline >= 20 GiB), or failed
  on a device-memory error.
head_is_fixed (the pre-registered kill lines, all must hold): peak GTT drops >= 8 GiB vs before (median of arms);
  median s/it is no more than 5% above before's (plus nothing: the A/A spread is reported beside it); and every after
  AVI md5 equals the before md5.
"""

from __future__ import annotations

import statistics

TITLE = "sd.cpp #2450 (Vulkan --offload-to-cpu weights in pageable RAM): MiniMax-H3 Q4_K on gfx1151"
MODE = "differential"
NEEDS = ["gpu", "linux", "exclusive_gpu", "nvidia", "windows"]
GTT_DROP_MIN = 8.0
SIT_MAX = 1.05
PIN_MIN = 20.0


def _sh(obs: dict) -> dict:
    for name in ("base", "head"):
        s = (obs.get(name) or {}).get("shared")
        if s:
            return s
    return (obs or {}).get("shared") or {}


def _arm(sh: dict, arm: str) -> list:
    return [r for r in sh.get("renders") or [] if r.get("arm") == arm]


def _ok(r: dict) -> bool:
    return r.get("rc") == 0 and isinstance(r.get("s_per_it"), (int, float)) and bool(r.get("md5"))


def _med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return statistics.median(xs) if xs else None


def summary(sh: dict) -> dict:
    s: dict = {}
    for arm in ("before", "after"):
        rs = _arm(sh, arm)
        ok = [r for r in rs if _ok(r)]
        sits = [r["s_per_it"] for r in ok]
        s[arm] = {"n": len(ok), "n_all": len(rs), "peak_gtt": _med([r.get("peak_gtt_used_gib") for r in rs]),
                  "gtt_delta": _med([r.get("peak_gtt_delta_gib") for r in rs]),
                  "base_gtt": _med([(r.get("before") or {}).get("gtt_used_gib") for r in rs]),
                  "s_it": _med(sits), "spread": (max(sits) - min(sits)) / _med(sits) if len(sits) > 1 else None,
                  "wall": _med([r.get("wall_s") for r in ok]), "md5": sorted({r["md5"] for r in ok}),
                  "rcs": [str(r.get("rc")) for r in rs],
                  "mem_fail": any("device lost" in str(r.get("tail")).lower() or "outofdevicememory" in
                                  str(r.get("tail")).lower() for r in rs if r.get("rc") != 0)}
    b, a = s["before"], s["after"]
    s["gtt_drop"] = b["peak_gtt"] - a["peak_gtt"] if b["peak_gtt"] is not None and a["peak_gtt"] is not None else None
    s["sit_ratio"] = a["s_it"] / b["s_it"] if a["s_it"] and b["s_it"] else None
    s["md5_equal"] = bool(b["md5"]) and b["md5"] == a["md5"]
    return s


def _f(x, nd = 3):
    return "-" if x is None else f"{x:.{nd}f}"


def gates(obs: dict) -> list:
    sh = _sh(obs)
    b = sh.get("bin") or {}
    rs = sh.get("renders") or []
    s = summary(sh)
    return [
        ("both sd-cli builds from one tree; guard absent before, present after",
         bool(b.get("before") and b.get("after")) and b.get("guard_before") is False and b.get("guard_after") is True,
         f"head {b.get('head')}, ggml patch failures {b.get('ggml_patch_failures')}, guard {b.get('guard_before')}"
         f"->{b.get('guard_after')}, skipped {sh.get('skipped')}, error {sh.get('error') or b.get('error')}"),
        ("both binaries list a Vulkan GPU", all((b.get(f"{x}_list_devices") or {}).get("gpu_listed")
                                                 for x in ("before", "after")),
         str((b.get("after_list_devices") or {}).get("out", ""))[-200:].replace("|", "/").replace("\n", " ")),
        ("every scheduled render ran; after rendered >= 2", bool(rs) and all(r.get("rc") != "skipped" for r in rs)
         and s["after"]["n"] >= 2, f"rcs before {s['before']['rcs']} after {s['after']['rcs']}"),
    ]


def table(obs: dict) -> str:
    sh = _sh(obs)
    b = sh.get("bin") or {}
    h = sh.get("host") or {}
    rows = [f"Fork tree {b.get('head')} (before sd-cli sha256 {str(b.get('before_sha256'))[:12]}, after "
            f"{str(b.get('after_sha256'))[:12]}); host GTT total {h.get('gtt_total_gib')} GiB, VRAM carve-out "
            f"{h.get('vram_total_gib')} GiB, RAM {h.get('mem_total_gib')} GiB; runner {sh.get('runner')}", "",
            "| # | arm | rc | baseline GTT GiB | peak GTT GiB | peak delta GiB | peak VRAM GiB | peak RSS GiB | "
            "s/it | sampling s | decode s | wall s | md5 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sh.get("renders") or []:
        rows.append(f"| {r.get('i')} | {r.get('arm')} | {r.get('rc')} | {(r.get('before') or {}).get('gtt_used_gib')} | "
                    f"{r.get('peak_gtt_used_gib')} | {r.get('peak_gtt_delta_gib')} | {r.get('peak_vram_used_gib')} | "
                    f"{r.get('peak_rss_gib')} | {r.get('s_per_it')} | {r.get('sampling_s')} | {r.get('decode_s')} | "
                    f"{r.get('wall_s')} | {r.get('md5')} |")
    s = summary(sh)
    rows += ["", f"GTT drop (median peaks) {_f(s['gtt_drop'], 2)} GiB (kill < {GTT_DROP_MIN}); s/it after/before "
                 f"{_f(s['sit_ratio'], 4)} (kill > {SIT_MAX}; A/A spread before {_f(s['before']['spread'], 4)}, after "
                 f"{_f(s['after']['spread'], 4)}); md5 equal {s['md5_equal']}"]
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    s = summary(_sh({"base": base}))
    return (s["before"]["gtt_delta"] or 0) >= PIN_MIN or s["before"]["mem_fail"]


def head_is_fixed(head: dict) -> bool:
    s = summary(_sh({"head": head}))
    return (s["gtt_drop"] is not None and s["gtt_drop"] >= GTT_DROP_MIN and s["sit_ratio"] is not None
            and s["sit_ratio"] <= SIT_MAX and s["md5_equal"])
