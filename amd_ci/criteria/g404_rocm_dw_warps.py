#!/usr/bin/env python3
"""Criteria G404: on gfx1151 the MoE dW kernel at 8 warps returns wrong dW / faults; the head caps ROCm dW at 4 warps.

  base_shows_defect  a dW config the BASE autotuner benchmarks (its own early_config_prune, in_space) gives wrong dW
                     (rel L2 vs fp64 over the bf16 bound), crashes or hangs in the space sweep AND again when re-run
                     alone in a fresh process; or the base launcher given the 64x128x64 s3 tile at 8 warps does
  head_is_fixed      the head's dW autotune space has no config over 4 warps, every head space job (small and real
                     dims, gate_up and down, fp32) is exact or OutOfResources (never benchmarked), the head launcher
                     given 8 warps is exact in every flip run, every head autotune pick is <= 4 warps and exact at
                     both GEMMs, and the head pytest passes

Gates: both states ran on gfx1151 ROCm and imported their own checkout; the space list was computed; the flip and
the small-dims dW sweeps ran in both states.
"""
from __future__ import annotations

TITLE = "G404: MoE dW kernel at 8 warps on gfx1151 (wrong dW, faults); ROCm dW capped at 4 warps"
MODE = "differential"
NEEDS = ["rocm", "gpu", "nvidia", "windows"]

FAIL = ("bad", "crash", "hang", "error", "worker_failed")
DW_SPACES = ("dW_small_gate_up", "dW_small_down", "dW_real_gate_up", "dW_real_down", "dW_fp32_small_gate_up")


def _recs(o, tag):
    return (((o or {}).get("space") or {}).get(tag) or {}).get("results") or []


def _envs(o):
    out = []
    for tag, r in ((o or {}).get("space") or {}).items():
        out.append((f"space {tag}", r.get("env")))
    for tag, r in ((o or {}).get("flip") or {}).items():
        out.append((f"flip {tag}", r.get("env")))
    out.append(("spacelist", ((o or {}).get("spacelist") or {}).get("env")))
    return out


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        out.append((f"{name} space list computed", ((o.get("spacelist") or {}).get("phase")) == "done",
                    str((o.get("spacelist") or {}).get("error"))[:300]))
        out.append((f"{name} flip ran", len(o.get("flip") or {}) == 6, str(list((o.get("flip") or {})))))
        for tag in ("dW_small_gate_up", "dW_small_down"):
            rs = _recs(o, tag)
            out.append((f"{name} {tag} swept", bool(rs) and "budget_stop_at" not in (o.get("space") or {}).get(tag, {}),
                        f"{len(rs)} jobs"))
        for what, env in _envs(o):
            if env is None:
                continue
            out.append((f"{name} {what} on gfx1151 ROCm", "gfx1151" in str(env.get("arch")) and bool(env.get("hip")),
                        str(env)[:200]))
            out.append((f"{name} {what} imported its own checkout",
                        str(env.get("unsloth", "")).startswith(str(o.get("checkout"))), str(env.get("unsloth"))))
    return out


def _confirmed(o, tag, rec):
    t = "_".join(map(str, rec["job"]["tile"]))
    c = ((o or {}).get("confirm") or {}).get(f"confirm_{tag}_{t}") or {}
    return any(r.get("status") in FAIL for r in c.get("results") or [])


def _flip_fails(o):
    return [t for t, r in ((o or {}).get("flip") or {}).items()
            if any(x.get("status") in FAIL for x in r.get("results") or [])]


def base_shows_defect(base):
    confirmed = []
    for tag in DW_SPACES:
        for rec in _recs(base, tag):
            if rec.get("in_space") and rec.get("status") in FAIL and _confirmed(base, tag, rec):
                confirmed.append(f"{tag} {rec['job']['tile']} {rec.get('status')}")
    flips = _flip_fails(base)
    if confirmed or flips:
        return True, f"in-space failing (confirmed alone): {confirmed[:12]}; failing flip runs: {flips}"
    return False, "no in-space dW config failed twice and the 8-warp flip tile was exact"


def head_is_fixed(head):
    why = []
    for tag in DW_SPACES:
        rs = _recs(head, tag)
        if not rs:
            why.append(f"{tag} not swept")
            continue
        over = [r["job"]["tile"] for r in rs if r["job"]["tile"][4] > 4]
        if over:
            why.append(f"{tag} space has >4 warps: {over[:4]}")
        bad = [(r["job"]["tile"], r.get("status")) for r in rs if r.get("status") not in ("ok", "oor")]
        if bad:
            why.append(f"{tag} failing: {bad[:6]}")
        if not any(r.get("status") == "ok" for r in rs):
            why.append(f"{tag} nothing ran")
    flips = _flip_fails(head)
    if flips:
        why.append(f"flip failing: {flips}")
    at = (head or {}).get("autotune") or {}
    if not at:
        why.append("no autotune run")
    for tag, r in at.items():
        pick = (r.get("picked") or {}).get("dW") or {}
        if not pick or pick.get("num_warps", 99) > 4:
            why.append(f"{tag} dW pick {pick} ({r.get('error') or r.get('autotune_error')})")
        pc = (r.get("pick_check") or {}).get("results") or []
        if len(pc) != 2 or any(x.get("status") != "ok" for x in pc):
            why.append(f"{tag} pick check {[x.get('status') for x in pc]}")
    if ((head or {}).get("pytest") or {}).get("rc") != 0:
        why.append(f"pytest rc {((head or {}).get('pytest') or {}).get('rc')}")
    return (not why), "; ".join(why) or "all head checks passed"


def _fmt(t):
    return "x".join(map(str, t[:3])) + f" s{t[3]} w{t[4]}"


def table(obs):
    rows = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        rows += [f"### {name}", "", "| sweep | jobs | ok | oor | failing (tile: status, first bad, max rel, in space) |",
                 "|---|---|---|---|---|"]
        for tag, r in (o.get("space") or {}).items():
            rs = r.get("results") or []
            fails = [f"{_fmt(x['job']['tile'])}: {x.get('status')} {x.get('bad')} "
                     f"{x.get('max_rel') and round(x['max_rel'], 4)} {'in' if x.get('in_space') else 'out'}"
                     for x in rs if x.get("status") in FAIL]
            rows.append(f"| {tag} | {len(rs)} | {sum(x.get('status') == 'ok' for x in rs)} | "
                        f"{sum(x.get('status') == 'oor' for x in rs)} | {'; '.join(fails)[:1500]} |")
        rows += ["", "| flip / confirm | statuses |", "|---|---|"]
        for tag, r in {**(o.get("flip") or {}), **(o.get("confirm") or {})}.items():
            rows.append(f"| {tag} | {[(x.get('status'), x.get('bad'), x.get('max_rel') and round(x['max_rel'], 4)) for x in r.get('results') or []]} |")
        rows += ["", "| autotune | completed | dW pick | dW best (tuner) | pick checks | warnings |", "|---|---|---|---|---|---|"]
        for tag, r in (o.get("autotune") or {}).items():
            pick = (r.get("picked") or {}).get("dW") or {}
            pc = [(x.get("status"), x.get("max_rel") and round(x["max_rel"], 4))
                  for x in (r.get("pick_check") or {}).get("results") or []]
            rows.append(f"| {tag} | {r.get('completed')} rc {r.get('rc')} | "
                        f"{pick.get('BLOCK_SIZE_M')}x{pick.get('BLOCK_SIZE_N')}x{pick.get('BLOCK_SIZE_K')} "
                        f"s{pick.get('num_stages')} w{pick.get('num_warps')} | {r.get('dW_best')} | {pc} | "
                        f"{str(r.get('log_warnings'))[:200]} |")
        rc = o.get("rootcause") or {}
        if rc:
            rows += ["", "| root cause config | variant | status | n_bad / checked | max rel | shared | regs | error |",
                     "|---|---|---|---|---|---|---|---|"]
            for ts, vs in rc.items():
                if ts == "configs":
                    continue
                for v, r in vs.items():
                    rows.append(f"| {ts} | {v} | {r.get('status')} rc {r.get('rc')} | {r.get('n_bad')} / "
                                f"{r.get('n_checked')} | {r.get('max_rel') and round(r['max_rel'], 4)} | "
                                f"{r.get('shared')} | {r.get('n_regs')} | {(r.get('error') or '')[:120]} |")
        if o.get("skipped_steps"):
            rows.append(f"\nskipped (budget): {o['skipped_steps']}")
        if o.get("pytest"):
            rows.append(f"\npytest rc {o['pytest'].get('rc')}: {str(o['pytest'].get('log_tail'))[-600:]}")
        rows.append("")
    return "\n".join(rows)
