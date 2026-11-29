#!/usr/bin/env python3
"""Criteria for probes/pel_probe.py: Studio's Qwen-VL patch embed at 16384 patches on gfx1151, cold MIOpen db.

base_shows_defect: base installs no rewrite on ROCm and at least one embed arm (bf16 / fp32 / h3) errors.
head_is_fixed: head installs the rewrite, every embed arm and the whole vision encode run (matmul engaged, finite),
and each embed output is within IEEE rounding of the stock conv run under MIOPEN_FIND_MODE=FAST and of a CPU fp64
oracle (fp32: 1e-4 x max(1, |ref|max); bf16: 2^-6 x max(1, |ref|max), two bf16 ulps at the output's magnitude).
"""
from __future__ import annotations

TITLE = "gfx1151: Studio Qwen-VL patch embed at 16384 patches on a cold MIOpen cache (Conv3d vs matmul rewrite)"
MODE = "differential"
NEEDS = ["gpu", "rocm", "windows", "nvidia"]
EMBEDS = ("embed_bf16", "embed_fp32", "embed_h3")


def _st(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _tol(name, absmax):
    return (2.0 ** -6 if name.endswith("bf16") else 1e-4) * max(1.0, float(absmax or 0))


def gates(obs):
    st = _st(obs)
    arms = {k: v.get("arms", {}) for k, v in st.items()}
    out = [("gfx1151 ROCm torch in every arm of every state",
            bool(arms) and all(r.get("arch") == "gfx1151" and r.get("hip") for a in arms.values() for r in a.values()),
            "; ".join(f"{k}: {sorted({str(r.get('arch')) for r in a.values()})} {sorted({str(r.get('torch')) for r in a.values()})}"
                      for k, a in arms.items()))]
    out.append(("all 7 arms ran in every state", all(len(a) == 7 for a in arms.values()),
                {k: list(a) for k, a in arms.items()}))
    out.append(("every arm started from an empty MIOpen user db + cache",
                all(not r.get("db_files_before") for a in arms.values() for r in a.values()), ""))
    out.append(("each state imported its own tree",
                all(str(r.get("module_file", "")).startswith(v.get("backend", "?")) for v in st.values()
                    for r in v.get("arms", {}).values() if r.get("module_file")),
                "; ".join(f"{k}: {next(iter(v.get('arms', {}).values()), {}).get('module_file')}" for k, v in st.items())))
    out.append(("base tree has no ROCm gate, head tree has it",
                (arms.get("base", {}).get("embed_bf16", {}).get("has_rocm_build") is False
                 and arms.get("head", {}).get("embed_bf16", {}).get("has_rocm_build") is True), ""))
    out.append(("stock conv reference (MIOPEN_FIND_MODE=FAST) ran in every state",
                all(a.get(f"ref_{d}", {}).get("verdict") == "ok" for a in arms.values() for d in ("bf16", "fp32", "h3")),
                {k: {d: a.get(f"ref_{d}", {}).get("verdict") for d in ("bf16", "fp32", "h3")} for k, a in arms.items()}))
    return out


def _err(r):
    return r.get("verdict") != "ok" or r.get("rc") not in (0,)


def base_shows_defect(base):
    a = base.get("arms", {})
    failed = [n for n in EMBEDS if _err(a.get(n, {}))]
    installed = [a.get(n, {}).get("installed") for n in EMBEDS]
    ok = bool(failed) and all(i == 0 for i in installed if i is not None)
    msgs = {n: (a.get(n, {}).get("error") or a.get(n, {}).get("log_tail") or "")[-200:].replace("\n", " ") for n in failed}
    return ok, f"failed {failed}, installed {installed}; {msgs}"


def _fixed(s):
    a = s.get("arms", {})
    why = []
    for n in EMBEDS:
        r = a.get(n, {})
        v = r.get("vs_fast_conv") or {}
        if _err(r):
            why.append(f"{n} errored: {(r.get('error') or r.get('log_tail') or '')[-200:]}")
            continue
        if not r.get("installed") or (r.get("linear_calls") or 0) < 3:
            why.append(f"{n} matmul not engaged (installed {r.get('installed')}, calls {r.get('linear_calls')})")
        if not all(x.get("finite") for x in r.get("steps", [])):
            why.append(f"{n} non-finite")
        if not v or v["maxabs"] > _tol(n, v.get("ref_absmax")):
            why.append(f"{n} vs FAST conv {v.get('maxabs')} > {_tol(n, v.get('ref_absmax'))}")
        if r.get("maxabs_vs_fp64") is None or r["maxabs_vs_fp64"] > _tol(n, r.get("oracle_absmax")):
            why.append(f"{n} vs fp64 {r.get('maxabs_vs_fp64')}")
    e = a.get("encode", {})
    if _err(e) or not e.get("installed") or not e.get("linear_calls") or not all(x.get("finite") for x in e.get("steps", [])):
        why.append(f"encode: verdict {e.get('verdict')} installed {e.get('installed')} calls {e.get('linear_calls')} "
                   f"{(e.get('error') or '')[-200:]}")
    return not why, "; ".join(why) or "every embed arm and the encode ran on the matmul, within IEEE rounding"


def head_is_fixed(head):
    return _fixed(head)


def state_is_fixed(name, obs):
    return _fixed(obs)


def table(obs):
    rows = ["| state | arm | find mode | verdict | installed | matmul calls | first call ms | later ms | "
            "max abs vs FAST conv (bitwise) | max abs vs fp64 | error |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in _st(obs).items():
        for n, r in v.get("arms", {}).items():
            steps = r.get("steps", [])
            c = r.get("vs_fast_conv") or {}
            rows.append(f"| {k} | {n} | {r.get('find_mode')} | {r.get('verdict')} rc {r.get('rc')} | {r.get('installed', '-')} | "
                        f"{r.get('linear_calls', '-')} | {steps[0].get('wall_ms') if steps else '-'} | "
                        f"{[x.get('wall_ms') for x in steps[1:]]} | {c.get('maxabs', '-')} ({c.get('bitwise', '-')}) | "
                        f"{r.get('maxabs_vs_fp64', '-')} | {str(r.get('error') or '')[-160:].replace(chr(10), ' ').replace('|', '/')} |")
    return "\n".join(rows)
