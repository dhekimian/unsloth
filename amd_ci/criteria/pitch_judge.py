#!/usr/bin/env python3
"""Criteria for probes/pitch_probe.py (r26 I-bb24fe60, gfx1151): fused-weight ROCm pitch, base tree vs head tree.
Every arm runs inside the head step (B = base, H = head, P = base with the pitch off), so only the head observation
is read. Rules, fixed before the run, per family:
  * every arm loaded and rendered (gate);
  * bytes: every H render (warm-ups included) equals the same-index B1 render, or, where it differs, B vs P differ too
    (the pitch-on vs pitch-off floor) - else REGRESSION;
  * time: median H denoise s <= median B denoise s * (1 + max(0.03, A/A)), A/A = the larger spread of the B arm
    medians and of the H arm medians;
  * memory is reported (unique DiT weight bytes and allocated after the timed renders, per arm), not gated.
"""

from __future__ import annotations

import statistics as st

TITLE = "gfx1151 r26 I-bb24fe60: ROCm weight pitch on fused QKV / gate-up (bf16 Qwen-Image-2.1, Z-Image-Turbo)"
MODE = "regression"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "windows", "nvidia", "multi_gpu"]


def _ok(rec):
    return bool(rec) and rec.get("verdict") == "ok" and rec.get("rc") == 0


def _den(rec):
    return [r.get("denoise_s") if isinstance(r.get("denoise_s"), (int, float)) else r.get("wall_s")
            for r in (rec or {}).get("renders") or [] if isinstance(r.get("wall_s"), (int, float))]


def _med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(st.median(xs), 3) if xs else None


def _fams(h):
    return [f for f in str((h.get("args") or {}).get("families") or "").split(",") if f]


def gates(obs: dict) -> list:
    h = obs.get("head") or {}
    env = h.get("env") or {}
    out = [("gfx1151", str(env.get("arch") or "").startswith("gfx1151"), str(env.get("arch"))),
           ("both trees present", bool(h.get("trees_exist")) and all((h.get("trees_exist") or {}).values()),
            str(h.get("trees_exist")))]
    for fam in _fams(h):
        arms = h.get(fam) or {}
        bad = {t: (r.get("error") or "")[:200] for t, r in arms.items() if not _ok(r)}
        out.append((f"{fam}: every arm loaded and rendered", bool(arms) and not bad, str(bad)[:600]))
    return out


def _family(h, fam):
    arms = h.get(fam) or {}
    G = {k: {t: r for t, r in arms.items() if t.startswith(k)} for k in "BHP"}
    timed, warm = h.get(f"{fam}_shas") or {}, h.get(f"{fam}_warm_shas") or {}
    shas = {t: list(warm.get(t) or []) + list(ss or []) for t, ss in timed.items()}
    b1 = shas.get("B1") or []

    def same(prefix):
        return [s == (b1[i] if i < len(b1) else None) for t, ss in shas.items() if t.startswith(prefix)
                for i, s in enumerate(ss)]
    h_ident = bool(same("H")) and all(same("H"))
    p_ident = bool(same("P")) and all(same("P"))
    worse = False
    L = []
    if not h_ident and p_ident:
        worse = True
        L.append(f"{fam}: BYTES DIFFER on head while pitch-off equals base: {h.get(f'{fam}_psnr')}")
    meds = {k: [m for m in (_med(_den(r)) for r in g.values()) if m] for k, g in G.items()}
    pooled = {k: _med([w for r in g.values() for w in _den(r)]) for k, g in G.items()}
    aa = max([max(x) / min(x) - 1 for x in (meds["B"], meds["H"]) if len(x) >= 2] or [0.0])
    tol = max(0.03, aa)
    bw, hw = pooled["B"], pooled["H"]
    slow = bool(bw and hw and hw > bw * (1 + tol))
    worse |= slow
    mem = {t: {"uniq": (r.get("pitch") or {}).get("unique_weight_gib"),
               "alloc": (r.get("pitch") or {}).get("memory_allocated_gib")} for t, r in arms.items()}
    L.append(f"{fam}: bytes H==B1 {h_ident} P==B1 {p_ident} | median denoise B {bw} H {hw} P {pooled['P']} "
             f"H/B {round(hw / bw, 4) if bw and hw else None} A/A {round(aa, 4)} -> {'SLOWER' if slow else 'ok'} "
             f"| mem {mem}")
    return worse, L


def head_is_worse(base: dict, head: dict) -> tuple:
    worse_any, lines = False, []
    for fam in _fams(head):
        w, L = _family(head, fam)
        worse_any |= w
        lines += L
    return worse_any, " ; ".join(lines)


def table(obs: dict) -> str:
    h = obs.get("head") or {}
    L = [f"env {h.get('env')} head tree {h.get('tree_sha')}"]
    for fam in _fams(h):
        for t, r in (h.get(fam) or {}).items():
            rows = r.get("renders") or []
            L.append(f"{fam} {t} ({r.get('tree')} {r.get('extra')}) {r.get('verdict')} rc {r.get('rc')} load "
                     f"{r.get('load_s')} s status {(r.get('status') or {}).get('speed_mode')} "
                     f"{(r.get('status') or {}).get('transformer_quant')} end {r.get('status_end')} "
                     f"walls {[x.get('wall_s') for x in rows]} denoise {[x.get('denoise_s') for x in rows]} "
                     f"peak {[x.get('alloc_gib') for x in rows]} now {[x.get('alloc_now_gib') for x in rows]} "
                     f"sha {[str(x.get('sha'))[:12] for x in (r.get('warm') or []) + rows]}")
            L.append(f"   pitch {r.get('pitch')}")
            if not _ok(r):
                L.append(f"   error {(r.get('error') or '')[:600]}")
        L.append(f"{fam} psnr {h.get(f'{fam}_psnr')}")
        if h.get(f"{fam}_error"):
            L.append(f"{fam}_error {h[f'{fam}_error'][-800:]}")
        L += _family(h, fam)[1]
    return "```\n" + "\n".join(L) + "\n```"
