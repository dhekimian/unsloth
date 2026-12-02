#!/usr/bin/env python3
"""Criteria G404: on gfx1151 (Triton 3.6) the per-expert MoE dW kernel returns wrong dW / faults for some tiles at
16 experts (4 and 8 warps); #20790 (merge commit vs its parent) reads each expert's row range with scalar loads on ROCm.

  base_shows_defect  a dW config the BASE autotuner benchmarks (its own early_config_prune, in_space) gives wrong dW
                     (rel L2 vs fp64 over the bf16 bound), crashes or hangs in the space sweep AND again when re-run
                     alone in a fresh process; or the base launcher given the 64x128x64 s3 8-warp tile does
  head_is_fixed      every head dW job over the FULL config list (small and real dims, gate_up and down, fp32) is
                     exact or OutOfResources, the head launcher given that tile is exact in every flip run, every head
                     autotune run completes (no fallback, no crash) with a pick exact at both GEMMs, and the head
                     pytest passes, and the old-cache replay (planted 64x128x64 s3 8-warp dW entry, loaded by
                     get_or_autotune_moe_kernels) returns that tile and runs it exact at both GEMMs

Gates: both states ran on gfx1151 ROCm and imported their own checkout; the space list was computed; the flip and
the small-dims dW sweeps ran in both states; the head's per-expert launches took the scalar row-range path.
"""
from __future__ import annotations

TITLE = "G404 / S19-D-6: per-expert MoE dW on gfx1151 before and after #20790 (scalar row range): full autotune space, cold tune, old-cache replay"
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
            out.append((f"{name} {tag} swept", len(rs) == 108 and "budget_stop_at" not in (o.get("space") or {}).get(tag, {}),
                        f"{len(rs)} jobs"))
            rows = [r.get("scalar_range") for r in rs if r.get("status") in ("ok", "bad")]
            want = name == "head"
            out.append((f"{name} {tag} scalar row-range path is {want}", bool(rows) and all(x is want for x in rows),
                        f"{sum(bool(x) for x in rows)} / {len(rows)} launched jobs passed SCALAR_ROW_RANGE"))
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
    # The Windows leg (--quick) runs only the small-dims spaces.
    for tag in (DW_SPACES[:2] if (head or {}).get("quick") else DW_SPACES):
        rs = _recs(head, tag)
        if not rs:
            why.append(f"{tag} not swept")
            continue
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
        if not pick or not r.get("completed") or r.get("rc") != 0 or r.get("context_alive") is not True:
            why.append(f"{tag} autotune completed {r.get('completed')} rc {r.get('rc')} pick {pick} "
                       f"({r.get('error') or r.get('autotune_error') or r.get('log_warnings')})"[:400])
        pc = (r.get("pick_check") or {}).get("results") or []
        if len(pc) != 2 or any(x.get("status") != "ok" for x in pc):
            why.append(f"{tag} pick check {[x.get('status') for x in pc]}")
    cache = (head or {}).get("cache") or {}
    if len(cache) != 2:
        why.append(f"cache replays ran: {len(cache)}")
    for tag, r in cache.items():
        pick = (r.get("picked") or {}).get("dW") or {}
        planted = [pick.get(k) for k in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "num_stages", "num_warps")]
        if planted != [64, 128, 64, 3, 8] or r.get("tuned"):
            why.append(f"{tag} did not replay the planted 8-warp tile: {planted} tuned={r.get('tuned')}")
        pc = (r.get("pick_check") or {}).get("results") or []
        if len(pc) != 2 or any(x.get("status") != "ok" for x in pc):
            why.append(f"{tag} replay check {[x.get('status') for x in pc]}")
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
        rows += ["", "| cache replay | planted dW returned | tuned | replay checks (gate_up, down) |", "|---|---|---|---|"]
        for tag, r in (o.get("cache") or {}).items():
            pick = (r.get("picked") or {}).get("dW") or {}
            pc = [(x.get("status"), x.get("bad"), x.get("max_rel") and round(x["max_rel"], 4))
                  for x in (r.get("pick_check") or {}).get("results") or []]
            rows.append(f"| {tag} | {pick.get('BLOCK_SIZE_M')}x{pick.get('BLOCK_SIZE_N')}x{pick.get('BLOCK_SIZE_K')} "
                        f"s{pick.get('num_stages')} w{pick.get('num_warps')} | {r.get('tuned')} | {pc} "
                        f"{(r.get('error') or '')[:120]} |")
        if o.get("gguf"):
            rows += ["", "| zoo GGUF grouped mm (not judged) | fused | status | n_bad / checked | max rel | stock rel | "
                     "buffer ops off | error |", "|---|---|---|---|---|---|---|---|"]
            for tag, r in o["gguf"].items():
                rows.append(f"| {tag} | {r.get('fused_ok')} | {r.get('status')} rc {r.get('rc')} | {r.get('n_bad')} / "
                            f"{r.get('n_checked')} | {r.get('max_rel') and round(r['max_rel'], 4)} | "
                            f"{r.get('stock_rel') and round(r['stock_rel'], 4)} | {r.get('buffer_ops_off')} | "
                            f"{(r.get('error') or '')[:120]} |")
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
