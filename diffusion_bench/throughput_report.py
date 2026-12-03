# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The throughput table of report.py: concurrent-clients records (run_cell options.concurrency) compared at EQUAL N.

Per comparison (one model x target x level, plan.py id ..._c<N>) and arm: the median outputs/min over the arm's runs,
its A/A band (relative spread of its repeated runs; a level that ran each arm once borrows the arm's widest band from
its A/A levels, labelled), p50 / p95 / p99 latency, queue-wait p50, peak VRAM over the concurrent window, the SM clock,
the batching / coalescing config, and quality: mean LPIPS of the arm's images against the SAME stack's reference (its
lowest-N batch-max-1 run of the same format, paired by prompt id and seed; the reference arm itself is scored against
its own A/A repeat = the noise floor). Ratio = arm / baseline arm (Studio unless --baseline); inside the wider of the
two bands = TIE.

Refused, never printed as a number: a comparison whose runs come from more than one VM (or one GPU), a pair whose SM
clocks differ by more than 3% (report.clock_rule), records that are not ok.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import common as C


def is_concurrent(rec: dict) -> bool:
    return isinstance(rec.get("throughput"), dict) or bool(((rec.get("cell") or {}).get("options") or {}).get("concurrency"))


def _opts(rec: dict) -> dict:
    return (rec.get("cell") or {}).get("options") or {}


def level(rec: dict) -> Optional[int]:
    v = _opts(rec).get("concurrency")
    return int(v) if v else None


def arm_label(rec: dict) -> str:
    arm = rec.get("arm") or _opts(rec).get("arm") or {}
    return str(arm.get("label") or f"{rec.get('backend')}_{(rec.get('cell') or {}).get('variant') or '?'}")


def stack(rec: dict) -> str:
    arm = rec.get("arm") or _opts(rec).get("arm") or {}
    import schema

    return str(arm.get("stack") or schema.stack_of(rec.get("backend")) or "?")


def comparison(rec: dict) -> str:
    arm = rec.get("arm") or _opts(rec).get("arm") or {}
    if arm.get("comparison"):
        return str(arm["comparison"])
    cell = rec.get("cell") or {}
    return f"{cell.get('family') or cell.get('card') or cell.get('model')}_c{level(rec)}"


def batching_of(rec: dict) -> str:
    """The batching config AND what the window showed (a config that never formed a batch is labelled serial)."""
    o = _opts(rec)
    tp = rec.get("throughput") or {}
    seen = tp.get("observed_batch_max")
    seen_s = f"; observed max batch {seen}" if seen is not None else "; batching not observable"
    if stack(rec) == "studio" and (rec.get("cell") or {}).get("kind") == "video":
        return _studio_video_batching(o)
    tier = f"[{o['tier_label']}] " if o.get("tier_label") else ""
    if int(o.get("request_batch") or 1) > 1:
        tier += f"one request of {int(o['request_batch'])} images; "
    tier += _race_of(tp)
    calls = (tp.get("batch_evidence") or {}).get("studio_call_sizes")
    calls_s = (f"; Studio batched calls {json.dumps(calls, sort_keys = True)}" if calls else "")
    if tp.get("batching_note"):
        return tier + tp["batching_note"] + calls_s
    return tier + _config_of(rec, o) + seen_s + calls_s


def _race_of(tp: dict) -> str:
    """Studio's measured batching race on this load (run_cell.studio_race), one clause per raced size."""
    sr = tp.get("studio_race")
    if not isinstance(sr, dict):
        return ""
    if sr.get("refused"):
        return f"(race refused by Studio: {str(sr['refused'])[:90]}) "
    if sr.get("error") or sr.get("skipped"):
        return f"(race not run: {sr.get('error') or sr.get('skipped')}) "
    parts = []
    for k, v in sorted((sr.get("sizes") or {}).items(), key = lambda kv: int(kv[0])):
        lb = v.get("speedup_lb")
        lb_s = f"lb {lb:.2f}" if isinstance(lb, (int, float)) else "lb ?"
        parts.append(f"{k}: {'promoted' if v.get('promoted') else 'no'} ({lb_s}"
                     f"{', serves' if v.get('serves') else ''})")
    inj = " + harness G2c" if sr.get("g2c_injected") else ""
    return f"(race {sr.get('s')} s: {'; '.join(parts) or 'no sizes'}{inj}) "


def batching_key(rec: dict) -> str:
    """batching_of without what the window observed: the configuration and tier an arm ran, for pairing arms."""
    o = _opts(rec)
    tp = rec.get("throughput") or {}
    if stack(rec) == "studio" and (rec.get("cell") or {}).get("kind") == "video":
        return _studio_video_batching(o)
    tier = f"[{o['tier_label']}] " if o.get("tier_label") else ""
    if int(o.get("request_batch") or 1) > 1:
        tier += f"one request of {int(o['request_batch'])} images; "
    return tier + (tp.get("batching_note") or _config_of(rec, o))


def _studio_video_batching(o: dict) -> str:
    """Studio video: Auto (serial on a resident load) or UNSLOTH_VIDEO_BATCH=force (queued clips share one denoise,
    #19831 / #19937); Studio exposes no video batch count (video_batch.STATS is not in /video/status), so a forced
    window is labelled, never claimed as observed batching."""
    tier = f"[{o['tier_label']}] " if o.get("tier_label") else ""
    mode = str(((o.get("server_env") or {}).get("UNSLOTH_VIDEO_BATCH")) or "auto")
    if mode.lower() in ("force", "always", "on", "1", "true", "yes"):
        return tier + "UNSLOTH_VIDEO_BATCH=force (Studio reports no video batch count: batching not observable)"
    return tier + "Auto (serial on a resident load; no video batch count in Studio status)"


def _config_of(rec: dict, o: dict) -> str:
    if o.get("engine_batching"):
        bc = (rec.get("throughput") or {}).get("batching") or {}
        return f"{o['engine_batching']} (max {bc.get('max_batch', '?')})"
    if stack(rec) == "studio":
        co = (rec.get("throughput") or {}).get("coalescing") or {}
        acc = (co.get("accounts") or {}).get("n")
        return (f"coalescing route {co.get('route') or o.get('studio_route') or '?'}, cap "
                f"{co.get('batch_max_env') or 'default'}, seeded join {'on' if co.get('seeded_env') == '1' else 'off'}, "
                f"{acc or 1} account(s)")
    if stack(rec) == "blineui":
        return "serial queue"
    fb = (rec.get("throughput") or {}).get("observed_batch_max")
    return f"observed batch {fb}" if fb else "-"


def _vm(rec: dict) -> tuple:
    return ((rec.get("target") or {}).get("vm_id"), (rec.get("gpu") or {}).get("uuid"))


def _band(vals: list) -> Optional[float]:
    vals = [v for v in vals if v is not None]
    if len(vals) < 2:
        return None
    med = C.stat_median(vals)
    return (max(vals) - min(vals)) / med if med else None


def _clock(rec: dict) -> Optional[float]:
    return ((rec.get("throughput") or {}).get("clocks") or {}).get("sm_mhz_mean") or \
        (rec.get("telemetry") or {}).get("sm_mhz_mean")


def _clock_view(rec: dict) -> dict:
    """The record as report.clock_rule reads it, with the concurrent window's clocks."""
    tp = rec.get("throughput") or {}
    tel = {**(rec.get("telemetry") or {}), **(tp.get("clocks") or {})}
    return {**rec, "telemetry": tel}


def _reference(rec: dict, recs: list) -> Optional[tuple]:
    """The same stack's quality reference: same family / format / target / render workload, batch-max 1 (engines) or the stack's only
    arm, the lowest concurrency level, ok; never ``rec`` itself (the reference arm pairs with its A/A repeat)."""
    cell = rec.get("cell") or {}
    fam, var = cell.get("family") or cell.get("card"), cell.get("variant")
    # a quantized arm (int8 / fp8 / auto / ...) is scored against its OWN stack's bf16 run at the same prompt ids and
    # seeds, preferring the same VM and the same Studio tree: the quality cost of the quantization, per stack
    quant = var not in ("bf16", "fp16", None)
    if quant:
        var = "bf16"
    cands = []
    for d2, r2 in recs:
        c2 = r2.get("cell") or {}
        if r2 is rec or r2.get("verdict") != "ok" or stack(r2) != stack(rec):
            continue
        if (c2.get("family") or c2.get("card")) != fam or c2.get("variant") != var:
            continue
        if (r2.get("target") or {}).get("name") != (rec.get("target") or {}).get("name"):
            continue
        # the same render workload (canvas, clip length, steps, ...): a 21-frame reference for a 121-frame arm is a
        # frame-count mismatch score.quality_vs_reference rejects, and would hide the matching full-length reference
        if _workload(r2) != _workload(rec):
            continue
        if _opts(r2).get("engine_batching") not in (None, "max1"):
            continue
        if int(_opts(r2).get("request_batch") or 1) > 1:
            continue  # a B-image request is the batched arm, never anyone's batch-1 reference
        pref = (0 if not quant else (_vm(r2)[0] != _vm(rec)[0]) * 2
                + (_opts(r2).get("studio_src") != _opts(rec).get("studio_src")))
        cands.append((pref, level(r2) or 0, str(r2.get("tag")), d2, r2))
    if not cands:
        return None
    top = min(c[:2] for c in cands)
    best = sorted(c[:3] + (i,) for i, c in enumerate(cands) if c[:2] == top)
    pick = cands[best[0][3]]
    return pick[3], pick[4]


NO_STEADY = "no steady window (overall rate only): no verdict"


def _steady(tp: dict) -> bool:
    """A run's window is a steady-state rate. Records from before the field: a window exists and is not the old
    requests <= clients rule (first completion onward), which measured only the spacing of one wave."""
    if "steady" in tp:
        return bool(tp["steady"])
    return tp.get("window") is not None and not str(tp.get("window_rule") or "").startswith("requests <= clients")


def _ratio_verdict(x: dict, y: dict) -> tuple:
    """(ratio x / y, verdict) at the wider of the two A/A bands (TIE inside it), or (ratio, "no A/A band"). A side
    with no steady window (requests <= clients, or no completion after the ramp-up) gets no faster / slower."""
    if not x.get("per_min") or not y.get("per_min"):
        return None, None
    r = round(x["per_min"] / y["per_min"], 4)
    if x.get("steady") is False or y.get("steady") is False:
        return r, NO_STEADY
    bands = [b for b in (x.get("band"), y.get("band")) if b is not None]
    if not bands:
        return r, "no A/A band"
    return r, "TIE" if abs(r - 1) <= max(bands) else ("faster" if r > 1 else "slower")


def _clock_qualified(verdict: Optional[str], ar: list, br: list, clock_rule) -> tuple:
    """(verdict, clock problem, note) after the SM-clock rule over every run behind a ratio: each arm run against
    each reference run, and each side's repeats against each other. Throttling only slows the throttled side: when
    the lower-clock side is the one that WON (beyond the band), its lead is a lower bound and is kept; the throttled
    side losing proves nothing (VOID), and a repeat-vs-repeat clock difference contaminates the band (VOID)."""
    clk_self = _clock_problem(ar, br, clock_rule, "self")
    clk = clk_self or _clock_problem(ar, br, clock_rule, "cross")
    if not clk:
        return verdict, None, None
    ca, cb = C.stat_median([_clock(r) for r in ar]), C.stat_median([_clock(r) for r in br])
    won = verdict if verdict in ("faster", "slower") else None
    if not clk_self and won and ca and cb and ca != cb and (ca < cb) == (won == "faster"):
        return (("faster (lower bound, throttled)" if won == "faster"
                 else "slower (lower bound for the baseline's lead, baseline throttled)"), clk,
                f"the {'arm' if won == 'faster' else 'baseline'} ran at the lower SM clock ({ca:.0f} vs {cb:.0f} MHz) "
                f"and still won: {clk}")
    return "VOID (clocks)", clk, None


def _gated_ratio(x: dict, y: dict) -> tuple:
    """_ratio_verdict, refused (None, "VOID (GPU gate)") when a run behind either arm failed its device gate."""
    if (x.get("gate_problems") or []) + (y.get("gate_problems") or []):
        return None, "VOID (GPU gate)"
    return _ratio_verdict(x, y)


def _format_ratios(entry: dict, baseline: str, runs_of: Optional[dict] = None, clock_rule=None) -> None:
    """A comparison holding several formats (the quantized leg): each quantized arm against its own stack's bf16 arm
    (the quantization's speed-up on this VM) and against the baseline stack's arm of the SAME format (stacks compared
    at equal format). Same comparison = same VM, level and request set. Clock-voided pairs stay out (left None)."""
    arms = entry.get("arms") or []
    # a comparison refused as a whole (runs from several VMs / GPUs) gives no ratio of any kind
    if len({a.get("format") for a in arms}) < 2 or entry.get("refused"):
        return

    def pair(x: dict, y: dict) -> tuple:
        r, v = _gated_ratio(x, y)
        if r is None or not runs_of or clock_rule is None:
            return r, v, None
        v, clk, note = _clock_qualified(v, runs_of.get(x["arm"]) or [], runs_of.get(y["arm"]) or [], clock_rule)
        return (None if v == "VOID (clocks)" else r), v, (note or clk)

    for a in arms:
        if a.get("format") in ("bf16", "fp16"):
            continue
        # The same stack's bf16 arm at the SAME configured batching / tier (not the observed batch sizes).
        own = next((b for b in arms if b["stack"] == a["stack"] and b.get("format") == "bf16"
                    and b.get("batching_key", b.get("batching")) == a.get("batching_key", a.get("batching"))), None)
        if own:
            a["ratio_vs_own_bf16"], a["verdict_vs_own_bf16"], clk = pair(a, own)
            if clk:
                a["clock_vs_own_bf16"] = clk
        same = next((b for b in arms if b["stack"] == baseline and b.get("format") == a.get("format")
                     and b is not a), None)
        if same:
            a["ratio_vs_baseline_same_format"], a["verdict_vs_baseline_same_format"], clk = pair(a, same)
            a["baseline_same_format"] = same["arm"]
            if clk:
                a["clock_vs_baseline_same_format"] = clk


def _workload(rec: dict) -> tuple:
    """The effective render workload of a run (options.generate overriding the cell): canvas, clip length, fps,
    steps, guidance. A band is borrowed and a quality reference is chosen only within one workload."""
    cell = rec.get("cell") or {}
    gen = _opts(rec).get("generate") or {}

    def eff(gkey, ckey):
        return gen.get(gkey, cell.get(ckey))
    return (eff("width", "width"), eff("height", "height"), eff("num_frames", "frames"), eff("fps", "fps"),
            eff("steps", "steps"), eff("guidance", "guidance"))


def _band_key(rec: dict, arm: str) -> tuple:
    """Where an arm's A/A band may be borrowed: the same target, VM and GPU, model and format, and the same render
    workload (_workload, plus the comparison id less its _c<level> suffix); only the level differs (a band measured on
    another card, or on 21-frame clips, says nothing about this workload's noise)."""
    vm, gpu = _vm(rec)
    cell = rec.get("cell") or {}
    stem = re.sub(r"_c\d+$", "", comparison(rec))
    return ((rec.get("target") or {}).get("name"), vm, gpu, cell.get("family"), cell.get("variant"),
            *_workload(rec), stem, arm)


def _clock_problem(arm_runs: list, base_runs: list, clock_rule, which: str = "all") -> Optional[str]:
    """The first SM-clock rule failure over the pairs that feed a ratio or a band, naming the pair. which: "cross"
    (each arm run against each baseline run), "self" (each arm's repeats against each other), or "all"."""
    pairs = [(rb, ra) for ra in arm_runs for rb in base_runs] if which in ("all", "cross") else []
    if which in ("all", "self"):
        for runs in (arm_runs, base_runs):
            pairs += [(x, y) for i, x in enumerate(runs) for y in runs[i + 1:]]
    for x, y in pairs:
        clk, _ = clock_rule(_clock_view(x), _clock_view(y))
        if clk:
            return f"{clk} ({x.get('tag')} vs {y.get('tag')})"
    return None


def table(recs: list, metrics=None, baseline: str = "studio", require_provenance: bool = False) -> dict:
    """{"comparisons": [...], "refused": [...], "problems": [...]} from [(dir, rec, verdict, reasons)].
    ``require_provenance``: an ok run whose provenance block is missing or incomplete (provenance.missing: engine
    version / SHA, model files' revision + sha256, attention backend, compile state) is VOID, never compared."""
    from report import clock_rule, gate_problems  # noqa: PLC0415

    conc = [(d, r, v, why) for d, r, v, why in recs if is_concurrent(r)]
    if require_provenance:
        import provenance as PV  # noqa: PLC0415

        conc = [(d, r, v, why) if v != "ok" or not PV.missing(r.get("provenance")) else
                (d, r, "VOID", list(why or []) + [f"provenance incomplete: {'; '.join(PV.missing(r.get('provenance')))}"])
                for d, r, v, why in conc]
    ok_recs = [(d, r) for d, r, v, _ in conc if v == "ok"]
    by_cmp: dict = {}
    for d, r, v, why in conc:
        by_cmp.setdefault(comparison(r), []).append((d, r, v, why))
    # each arm's A/A bands at the levels that repeated it (borrowed by its single-run levels)
    arm_bands: dict = {}
    for cmp_id, rows in by_cmp.items():
        per: dict = {}
        for d, r, v, _ in rows:
            if v == "ok":
                per.setdefault(arm_label(r), []).append(r)
        for arm, runs in per.items():
            # a band lends only when its own runs are valid: one VM / GPU, every GPU gate passed, every run steady, the
            # repeats within the pairwise clock rule (a VOID or capped level must not lend its spread to a steady one)
            if len({_vm(r) for r in runs}) > 1 or any(gate_problems(r) for r in runs) or \
                    any(not _steady(r.get("throughput") or {}) for r in runs) or \
                    _clock_problem(runs, [], clock_rule, "self"):
                continue
            b = _band([(r.get("throughput") or {}).get("per_min") for r in runs])
            if b is not None:
                # keyed on this arm's own run (its format), not the comparison's first row: a two-format comparison
                # files each format's band where that format's single-run levels look it up
                arm_bands.setdefault(_band_key(runs[0], arm), []).append((level(runs[0]), b))
    out: dict = {"comparisons": [], "refused": [], "problems": []}
    for cmp_id in sorted(by_cmp, key = lambda k: (k.rsplit("_c", 1)[0], level(by_cmp[k][0][1]) or 0,
                                                  int(_opts(by_cmp[k][0][1]).get("request_batch") or 1))):
        rows = by_cmp[cmp_id]
        lvl = level(rows[0][1])
        fam = (rows[0][1].get("cell") or {}).get("family")
        vms = {_vm(r) for _, r, v, _ in rows if v == "ok"}
        entry = {"comparison": cmp_id, "family": fam, "level": lvl,
                 "request_batch": int(_opts(rows[0][1]).get("request_batch") or 1),
                 "target": (rows[0][1].get("target") or {}).get("name"), "arms": [], "not_ok": []}
        if len({vm for vm, _ in vms}) > 1 or len({g for _, g in vms if g}) > 1:
            entry["refused"] = (f"cross-VM pair: runs from {sorted(str(x) for x in vms)}; throughput is compared only "
                                "between runs on one VM and one GPU")
            out["refused"].append({"comparison": cmp_id, "reason": entry["refused"]})
        arms: dict = {}
        for d, r, v, why in rows:
            if v != "ok":
                entry["not_ok"].append({"tag": r.get("tag"), "verdict": v, "reason": "; ".join(why)[:300]})
                continue
            arms.setdefault(arm_label(r), []).append((d, r))
        # the baseline arm: the stack's "main" arm when several arms of it ran (a Studio main vs PR pair), else its first
        cands = sorted(a for a, runs in arms.items() if stack(runs[0][1]) == baseline)
        # several formats of the baseline stack (the quantized leg): the bf16 one is the baseline
        dense = [a for a in cands if (arms[a][0][1].get("cell") or {}).get("variant") in ("bf16", "fp16")]
        pool = dense or cands
        base_label = next((a for a in pool if a.endswith("_main")), pool[0] if pool else None)
        for label, runs in sorted(arms.items(), key = lambda kv: (kv[0] != base_label, kv[0])):
            tps = [r["throughput"] for _, r in runs]
            vals = [t.get("per_min") for t in tps]
            band = _band(vals)
            band_src = "A/A at this level" if band is not None else None
            if band is None and arm_bands.get(_band_key(runs[0][1], label)):
                lv, band = max(arm_bands[_band_key(runs[0][1], label)], key = lambda x: x[1])
                band_src = f"borrowed: widest A/A band of this arm (level {lv})"
            r0 = runs[0][1]
            row = {"arm": label, "stack": stack(r0), "format": (r0.get("cell") or {}).get("variant"),
                   "batching": batching_of(r0), "batching_key": batching_key(r0), "runs": len(runs), "per_min": C.stat_median(vals),
                   "per_min_runs": vals, "unit": tps[0].get("unit"), "band": None if band is None else round(band, 4),
                   "band_source": band_src,
                   "latency_p50": C.stat_median([(t.get("latency_s") or {}).get("p50") for t in tps]),
                   "latency_p95": C.stat_median([(t.get("latency_s") or {}).get("p95") for t in tps]),
                   "latency_p99": C.stat_median([(t.get("latency_s") or {}).get("p99") for t in tps]),
                   "queue_wait_p50": C.stat_median([((t.get("queue_wait_s") or {}).get("p50")) for t in tps]),
                   "queue_wait_p95": C.stat_median([((t.get("queue_wait_s") or {}).get("p95")) for t in tps]),
                   **batch_provenance(tps),
                   "memory_mode": _arm_memory_mode([r for _, r in runs]),
                   "peak_vram_gib": max([x for t in tps for x in (t.get("peak_vram_over_base_gib"),
                                                                  t.get("peak_vram_own_gib")) if x is not None],
                                        default = None),
                   "sm_mhz": C.stat_median([_clock(r) for _, r in runs]),
                   "flags": sorted({t["flag"] for t in tps if t.get("flag")}),
                   # every run behind the median has a steady window (records before this field: from window)
                   "steady": all(_steady(t) for t in tps),
                   "tags": [r.get("tag") for _, r in runs],
                   # the device gate of every run behind this arm's median and band (report.gate_problems)
                   "gate_problems": [p for _, r in runs for p in gate_problems(r)]}
            if metrics is not None:
                row["quality"] = _quality(runs, ok_recs, metrics)
            entry["arms"].append(row)
        base = next((a for a in entry["arms"] if a["arm"] == base_label), None)
        for a in entry["arms"]:
            if base is None or a is base or not a["per_min"] or not base["per_min"] or entry.get("refused"):
                continue
            if a["format"] != base["format"]:
                a["verdict"] = f"no ratio: {a['format']} vs the baseline's {base['format']} (different formats)"
                continue
            a["ratio_vs_base"] = round(a["per_min"] / base["per_min"], 4)
            if "_nocg" in a["arm"] and not a["arm"].endswith("main_nocg"):
                twin = next((b for b in entry["arms"] if b["arm"].endswith("main_nocg") and b["format"] == a["format"]),
                            None)
                if twin and twin.get("per_min"):
                    # the same rules as the default-tier ratio: GPU gates and the SM-clock rule over every run behind
                    # the pair (a contended or throttled main_nocg must not publish a ratio)
                    r_t, v_t = _gated_ratio(a, twin)
                    if r_t is not None:
                        v_t, clk_t, note_t = _clock_qualified(v_t, [r for _, r in arms[a["arm"]]],
                                                              [r for _, r in arms[twin["arm"]]], clock_rule)
                        if v_t == "VOID (clocks)":
                            r_t = None
                        if note_t or clk_t:
                            a["clock_vs_same_tier_main"] = note_t or clk_t
                    a["ratio_vs_same_tier_main"], a["verdict_vs_same_tier_main"] = r_t, v_t
            bands = [b for b in (a["band"], base["band"]) if b is not None]
            if not a["steady"] or not base["steady"]:
                a["verdict"] = NO_STEADY
            elif bands:
                a["verdict"] = "TIE" if abs(a["ratio_vs_base"] - 1) <= max(bands) else (
                    "faster" if a["ratio_vs_base"] > 1 else "slower")
            else:
                a["verdict"] = "no A/A band"
            # every run that feeds the ratio or a band: each arm run against each baseline run, and each arm's
            # repeats against each other (a throttled repeat moves the median and widens the band)
            ar, br = [r for _, r in arms[a["arm"]]], [r for _, r in arms[base["arm"]]]
            a["verdict"], clk, note = _clock_qualified(a.get("verdict"), ar, br, clock_rule)
            if clk:
                a["clock_problem"] = clk
            if note:
                a["clock_note"] = note
        # a run whose GPU gate timed out (contended card) or could not run never feeds a speed verdict: the same rule
        # report.pair_problems applies to single-client pairs, on every run behind the arm and the baseline
        for a in entry["arms"]:
            if a is base or base is None or entry.get("refused") or a.get("ratio_vs_base") is None:
                continue
            gp = a["gate_problems"] + base["gate_problems"]
            if gp:
                a["gate_problem"] = "; ".join(gp)[:400]
                a["verdict"] = "VOID (GPU gate)"
        for a in entry["arms"]:
            if base is None or a is base:
                continue
            ok_mm, note = C.memory_modes_match(a["memory_mode"][0], base["memory_mode"][0])
            if ok_mm and entry.get("refused"):
                ok_mm, note = False, f"comparison refused ({entry['refused']}): peak VRAM not compared"
            vr = (round(a["peak_vram_gib"] / base["peak_vram_gib"], 4)
                  if ok_mm and a.get("peak_vram_gib") and base.get("peak_vram_gib") else None)
            a["peak_vram_vs_base"] = {"comparable": ok_mm, "ratio": vr, "note": note}
        _format_ratios(entry, baseline, {k: [r for _, r in v] for k, v in arms.items()}, clock_rule)
        entry["baseline"] = base_label
        entry["vm"] = sorted({str(vm) for vm, _ in vms})
        if metrics is not None and lvl == min(level(r) or 0 for _, r, _, _ in conc):
            entry["cross_stack"] = _cross_stack(arms, metrics)
        out["comparisons"].append(entry)
    # levels of one model on different VMs: a scaling curve across them is a cross-VM comparison
    fams: dict = {}
    for e in out["comparisons"]:
        fams.setdefault(e["family"], set()).update(e.get("vm") or [])
    out["scaling_cross_vm"] = {f: sorted(v) for f, v in fams.items() if len(v) > 1}
    return out


def batch_provenance(tps: list) -> dict:
    """Per-arm batch histogram over the runs that recorded one; old records are never derived after the fact."""
    hists = [t.get("batch_histogram") for t in tps]
    have = [h for h in hists if isinstance(h, dict) and isinstance(h.get("sizes"), dict)]
    summed: dict = {}
    for h in have:
        for k, v in h["sizes"].items():
            summed[k] = summed.get(k, 0) + int(v)
    srcs = sorted({str(h.get("source")) for h in hists if isinstance(h, dict) and h.get("source")})
    unlogged = sum(int(h.get("requests_unlogged") or 0) for h in have)
    outs = [t.get("batching_outcome") for t in tps]
    reasons = sorted({str(o["reason"]) for o in outs if isinstance(o, dict) and o.get("reason")})
    recorded = [o for o in outs if isinstance(o, dict)]
    return {"batch_hist": {str(k): summed[k] for k in sorted(summed, key = int)} if have else None,
            "batch_hist_runs": [len(have), len(tps)], "batch_hist_sources": srcs, "batch_hist_unlogged": unlogged,
            "not_batched_reasons": reasons if recorded else None, "outcome_runs": [len(recorded), len(tps)]}


def _arm_memory_mode(runs: list) -> tuple:
    modes = {C.memory_mode(r) for r in runs}
    if len(modes) == 1:
        return next(iter(modes))
    if any(m is None for m, _ in modes):
        return None, C.UNAV_MEM_MODE + " in some runs"
    return None, "mixed: " + ", ".join(sorted(str(m) for m, _ in modes))


def hist_text(a: dict) -> str:
    h = a.get("batch_hist")
    if h is None:
        return "UNAVAILABLE"
    txt = " ".join(f"{k}x{v}" for k, v in h.items()) or "none"
    have, n = a.get("batch_hist_runs") or [0, 0]
    if have != n:
        txt += f" ({have}/{n} runs)"
    if a.get("batch_hist_unlogged"):
        txt += f" +{a['batch_hist_unlogged']} unlogged"
    if any(str(x).startswith("inferred") for x in a.get("batch_hist_sources") or []):
        txt += " (inferred)"
    return txt


MIN_CROSS_PAIRED = 8


def _cross_stack(arms: dict, metrics) -> dict:
    """At the lowest level: each arm's images vs the baseline UI's run of the same format (same ids and seeds).
    Different stacks draw different noise for one seed, so this is a sanity bound (the cross-framework floor), not
    a quality ranking; fewer than MIN_CROSS_PAIRED pairs is flagged."""
    import score  # noqa: PLC0415

    ref = {runs[0][1].get("cell", {}).get("variant"): runs[0] for a, runs in arms.items()
           if stack(runs[0][1]) == "blineui"}
    out = {}
    for label, runs in arms.items():
        d, r = runs[0]
        fmt = (r.get("cell") or {}).get("variant")
        if stack(r) == "blineui" or fmt not in ref:
            continue
        rd, rr = ref[fmt]
        try:
            q = score.quality_vs_reference(Path(d), r, Path(rd), rr, metrics)
        except Exception as exc:  # noqa: BLE001
            out[label] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        out[label] = {"vs": rr.get("tag"), "lpips": q.get("lpips"), "n_paired": q.get("n_paired"),
                      "flag": None if (q.get("n_paired") or 0) >= MIN_CROSS_PAIRED else
                      f"only {q.get('n_paired')} pairs (< {MIN_CROSS_PAIRED})"}
    return out


def _quality(runs: list, ok_recs: list, metrics) -> dict:
    import score  # noqa: PLC0415

    d, r = runs[0]
    ref = _reference(r, ok_recs)
    if ref is None:
        return {"ref": None, "why": "no same-stack batch-max-1 reference of this format"}
    rd, rr = ref
    try:
        q = score.quality_vs_reference(Path(d), r, Path(rd), rr, metrics)
    except Exception as exc:  # noqa: BLE001
        return {"ref": rr.get("tag"), "error": f"{type(exc).__name__}: {exc}"}
    return {"ref": rr.get("tag"), "lpips": q.get("lpips"), "psnr": q.get("psnr"), "n": q.get("n_paired"),
            "identical": q.get("identical")}


def markdown(tp: dict) -> list:
    if not tp or not (tp.get("comparisons") or tp.get("refused")):
        return []
    L = ["## Throughput (concurrent clients, compared at equal N)", "",
         "outputs/min over the steady window (from the N-th completion: ramp-up excluded), median over the arm's "
         "fresh-process runs. Band = the arm's A/A spread; ratio = arm / baseline arm, inside the wider band = TIE. "
         "LPIPS = the arm's images vs the same stack's lowest-N batch-max-1 run (same prompt ids and seeds).", ""]
    for e in tp["comparisons"]:
        rb_s = (f" / one user, one request of {e['request_batch']} images" if (e.get("request_batch") or 1) > 1
                else "")
        L += [f"### {e['family']} / N = {e['level']}{rb_s} / {e['target']} [{e['comparison']}]", ""]
        if e.get("refused"):
            L += [f"REFUSED: {e['refused']}", ""]
            continue
        L += ["| arm | format | batching | runs | per min | band | ratio vs base | ratio vs same-tier main | verdict | "
              "p50 s | p95 s | p99 s | "
              "queue p50 s | queue p95 s | realized batch sizes (size x calls) | peak VRAM GiB | memory mode | SM MHz | "
              "LPIPS vs own ref |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for a in e["arms"]:
            q = a.get("quality") or {}
            lp = q.get("lpips")
            L.append(f"| {a['arm']}{' (base)' if a['arm'] == e.get('baseline') else ''} | {a['format']} | {a['batching']} "
                     f"| {a['runs']} | {_f(a['per_min'], 2)} {a['unit']} | {_pct(a['band'])}"
                     f"{'*' if a.get('band_source', '') and 'borrowed' in a['band_source'] else ''} | "
                     f"{_f(a.get('ratio_vs_base'), 3)} | {_same_tier(a)} | "
                     f"{a.get('verdict', '-')} | {_f(a['latency_p50'])} | "
                     f"{_f(a['latency_p95'])} | {_f(a['latency_p99'])} | {_f(a['queue_wait_p50'])} | "
                     f"{_f(a.get('queue_wait_p95'))} | {hist_text(a)} | "
                     f"{_f(a['peak_vram_gib'])}{'' if (a.get('peak_vram_vs_base') or {}).get('comparable', True) else ' (n/c)'} | "
                     f"{(a.get('memory_mode') or (None, 'UNAVAILABLE'))[1]} | {_f(a['sm_mhz'], 0)} | "
                     f"{_f(lp, 4) if lp is not None else (q.get('why') or q.get('error') or '-')} |")
        fr = [a for a in e["arms"] if a.get("ratio_vs_own_bf16") is not None
              or a.get("ratio_vs_baseline_same_format") is not None]
        if fr:
            L += ["", "Quantized arms (same VM, level and requests): speed against the stack's own bf16 arm, and against "
                  "the baseline stack's arm of the same format; LPIPS is against the stack's own bf16 images.", "",
                  "| arm | format | vs own bf16 | verdict | vs baseline, same format | verdict | LPIPS vs own bf16 |",
                  "|---|---|---|---|---|---|---|"]
            for a in fr:
                q = a.get("quality") or {}
                vs = f"{_f(a.get('ratio_vs_baseline_same_format'), 3)} ({a['baseline_same_format']})" \
                    if a.get("baseline_same_format") else "-"
                L.append(f"| {a['arm']} | {a['format']} | {_f(a.get('ratio_vs_own_bf16'), 3)} | "
                         f"{a.get('verdict_vs_own_bf16') or '-'} | {vs} | {a.get('verdict_vs_baseline_same_format') or '-'} "
                         f"| {_f(q.get('lpips'), 4) if q.get('lpips') is not None else '-'} |")
            L.append("")
        for a in e["arms"]:
            if a.get("clock_note"):
                L.append(f"- {a['arm']}: {a['verdict']}: {a['clock_note']}")
            elif a.get("clock_problem"):
                L.append(f"- {a['arm']}: {a['clock_problem']}")
            if a.get("gate_problem"):
                L.append(f"- {a['arm']}: {a['verdict']}: {a['gate_problem']}")
            for fl in a.get("flags") or []:
                L.append(f"- {a['arm']}: {fl}")
        for a in e["arms"]:
            rs = a.get("not_batched_reasons")
            if rs is None and a.get("batch_hist") is None:
                L.append(f"- {a['arm']}: batching outcome UNAVAILABLE (records predate the batch histogram export)")
            for x in rs or []:
                L.append(f"- {a['arm']}: not batched / rejected: {x}")
            pv = a.get("peak_vram_vs_base") or {}
            if pv.get("note"):
                L.append(f"- {a['arm']}: peak VRAM vs {e.get('baseline')} {pv['note']} (n/c)")
            elif pv.get("ratio") is not None:
                L.append(f"- {a['arm']}: peak VRAM {pv['ratio']:.3f}x {e.get('baseline')} (same memory mode "
                         f"{(a.get('memory_mode') or (None,))[0]})")
        for x in e.get("not_ok") or []:
            L.append(f"- {x['tag']}: {x['verdict']} ({x['reason']})")
        for lab, q in (e.get("cross_stack") or {}).items():
            L.append(f"- cross-stack LPIPS {lab} vs the baseline UI ({q.get('vs')}): {_f(q.get('lpips'), 4)} over "
                     f"{q.get('n_paired')} pairs" + (f" [{q['flag']}]" if q.get("flag") else "")
                     + " (different noise per stack: a sanity bound, not a ranking)")
        L.append(f"- VM: {', '.join(e.get('vm') or ['?'])}")
        L.append("")
    for fam, vms in (tp.get("scaling_cross_vm") or {}).items():
        L.append(f"> {fam}: its levels ran on different VMs ({', '.join(vms)}): compare arms within a level; a "
                 "scaling curve across levels is a cross-VM comparison.")
    if any("borrowed" in (a.get("band_source") or "") for e in tp["comparisons"] for a in e["arms"]):
        L += ["\\* band borrowed from the arm's own A/A levels (this level ran each arm once).", ""]
    return L


def _same_tier(a: dict) -> str:
    v = a.get("verdict_vs_same_tier_main")
    if a.get("ratio_vs_same_tier_main") is None:
        return v if v and v.startswith("VOID") else "-"
    return _f(a["ratio_vs_same_tier_main"], 3) + (f" ({v})" if v and v not in ("faster", "slower", "TIE") else "")


def _f(v, nd: int = 3) -> str:
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, (int, float)) else str(v))


def _pct(v) -> str:
    return "-" if v is None else f"{100 * v:.1f}%"
