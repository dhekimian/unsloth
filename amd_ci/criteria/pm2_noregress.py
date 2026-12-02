#!/usr/bin/env python3
"""Criteria for probes/pm2_probe.py (post-merge Dec 2, gfx1151): BASE tree vs HEAD tree, Studio Auto, four families.
Every arm runs inside the head step (B = base tree, H = head tree, order B1 H1 H2 B2), so the judgement reads the
head observation only. Rules, fixed before the run, per family:
  * every arm loaded and rendered (gate);
  * pick: the Auto record (transformer_quant, text_encoder_quant, speed_mode, memory / offload) of every H arm equals
    the B arms'. A changed pick is a finding (REGRESSION line naming it) for the reader to check against #20787;
  * bytes: where the pick is unchanged and the B arms agree with each other, every H render sha (warm-up renders included) equals the same-index
    B1 sha; a differing render is reported with its PSNR (REGRESSION when B1 == B2 bit for bit);
  * time: median H render wall <= median B wall * (1 + max(0.03, A/A)), A/A = max relative spread of the B arm
    medians and of the H arm medians;
  * a family whose H arms fail while its B arms pass is a REGRESSION.
"""

from __future__ import annotations

import statistics as st

TITLE = "gfx1151 post-merge PM (BASE 0e1095a1d8 vs HEAD 29f0a03665): Studio Auto picks, bytes, NaN, render time, #20915 env"
KNOWN_PREEXISTING = {"q21"}  # Windows q21 1024 NaN on base (this morning); #20915 targets it
RT = ("PAL_DISABLE_SDMA", "AMD_SERIALIZE_COPY")
MODE = "regression"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "windows", "nvidia", "multi_gpu"]
PICK_KEYS = ("transformer_quant", "text_encoder_quant", "speed_mode", "memory_mode", "offload_policy",
             "attention_backend", "dtype", "precision")


def _ok(rec):
    return bool(rec) and rec.get("verdict") == "ok" and rec.get("rc") == 0


def _walls(rec):
    return [r.get("wall_s") for r in (rec or {}).get("renders") or [] if isinstance(r.get("wall_s"), (int, float))]


def _med(xs):
    return round(st.median(xs), 3) if xs else None


RESOLVED_KEYS = ("transformer_quant", "text_encoder_quant", "speed_mode", "memory_mode", "attention_backend",
                 "int8_attention", "cpu_offload", "transformer_cache", "cuda_graph")


def _pick(rec):
    s = (rec or {}).get("status") or {}
    out = {k: s.get(k) for k in PICK_KEYS if k in s}
    res = s.get("resolved") or {}
    for k in RESOLVED_KEYS:
        v = res.get(k)
        if isinstance(v, dict):
            out[f"r.{k}"] = v.get("value")
    return out


def _fams(h):
    return [f for f in str((h.get("args") or {}).get("families") or "").split(",") if f]


def gates(obs: dict) -> list:
    h = obs.get("head") or {}
    env = h.get("env") or {}
    out = [("gfx1151", str(env.get("arch") or "").startswith("gfx1151"), str(env.get("arch"))),
           ("both trees present", all((h.get("trees_exist") or {}).values()) and bool(h.get("trees_exist")),
            str(h.get("trees_exist")))]
    for fam in _fams(h):
        arms = h.get(fam) or {}
        b_ok = [t for t, r in arms.items() if t.startswith("B") and _ok(r)]
        win = h.get("platform") == "win32"
        for t_, r in arms.items():
            e = r.get("rt_env_after_core_inference") or {}
            want = {"PAL_DISABLE_SDMA": "1", "AMD_SERIALIZE_COPY": "3"} if (win and t_.startswith("H")) else \
                {"PAL_DISABLE_SDMA": None, "AMD_SERIALIZE_COPY": None}
            got = {k: e.get(k) for k in RT}
            out.append((f"{fam} {t_}: #20915 env after core.inference import == {want}", got == want,
                        f"got {got}; before import {r.get('rt_env_before_import')}"))
        if fam in KNOWN_PREEXISTING and all(not _ok(r) and "NaN" in str(r.get("error")) for t_, r in arms.items()
                                            if t_.startswith("B")):
            continue
        out.append((f"{fam}: base arms loaded and rendered", bool(b_ok) and len(b_ok) == sum(t.startswith("B") for t in arms),
                    f"{len(b_ok)} ok; errors " + str({t: (r.get("error") or "")[:200] for t, r in arms.items()
                                                         if not _ok(r)})[:600]))
        guards = [g for r in arms.values() for g in (r.get("guards") or [])]
        present = any(v is True for r in arms.values() for v in (r.get("guards_present") or {}).values())
        out.append((f"{fam}: decision hooks installed", present, f"{len(guards)} calls recorded"))
    return out


def _family(h, fam):
    """(worse: bool, lines)"""
    arms = h.get(fam) or {}
    L, worse = [], False
    B = {t: r for t, r in arms.items() if t.startswith("B")}
    H = {t: r for t, r in arms.items() if t.startswith("H")}
    if fam in KNOWN_PREEXISTING and B and not any(_ok(r) for r in B.values()):
        hs = {t_: ("ok" if _ok(r) else (r.get("error") or "")[:200]) for t_, r in H.items()}
        bs = {t_: (r.get("error") or "")[:200] for t_, r in B.items()}
        bad = not all(_ok(r) for r in H.values())
        return False, [f"{fam}: KNOWN PRE-EXISTING on base: base arms {bs}; head arms {hs} -> "
                       f"{'unchanged on head' if bad else 'head renders clean (the #20915 effect)'}"]
    if any(_ok(r) for r in B.values()) and not all(_ok(r) for r in H.values()):
        return True, [f"{fam}: REGRESSION head arm failed: " + str({t: (r.get('error') or '')[:300] for t, r in H.items()
                                                                    if not _ok(r)})]
    bp = {t: _pick(r) for t, r in B.items()}
    hp = {t: _pick(r) for t, r in H.items()}
    ref = next(iter(bp.values()), {})
    changed = any(p != ref for p in hp.values())
    if changed:
        worse = True
        L.append(f"{fam}: PICK CHANGED base {ref} head {next(iter(hp.values()), {})}")
    timed, warm = h.get(f"{fam}_shas") or {}, h.get(f"{fam}_warm_shas") or {}
    shas = {t: list(warm.get(t) or []) + list(ss or []) for t, ss in timed.items()}
    b1 = shas.get("B1") or []
    b_same = all(ss == b1 for t, ss in shas.items() if t.startswith("B"))
    h_same = [s == (b1[i] if i < len(b1) else None) for t, ss in shas.items() if t.startswith("H")
              for i, s in enumerate(ss)]
    ident = bool(h_same) and all(h_same) and all(s for s in b1)
    if not changed and not ident:
        if b_same:
            worse = True
            L.append(f"{fam}: BYTES DIFFER with the same pick (base deterministic): {h.get(f'{fam}_psnr')}")
        else:
            L.append(f"{fam}: base renders differ between B arms (non-deterministic); psnr {h.get(f'{fam}_psnr')}")
    bmeds = [m for m in (_med(_walls(r)) for r in B.values()) if m]
    hmeds = [m for m in (_med(_walls(r)) for r in H.values()) if m]
    bw = _med([w for r in B.values() for w in _walls(r)])
    hw = _med([w for r in H.values() for w in _walls(r)])
    aa = max([max(x) / min(x) - 1 for x in (bmeds, hmeds) if len(x) >= 2] or [0.0])
    tol = max(0.03, aa)
    slow = bool(bw and hw and hw > bw * (1 + tol))
    if slow:
        worse = True
    L.append(f"{fam}: pick base {ref} | head same {not changed} | bytes identical {ident} (B1==B2 {b_same}) | "
             f"median wall B {bw} s H {hw} s ratio {round(hw / bw, 4) if bw and hw else None} A/A {round(aa, 4)} "
             f"tol {round(tol, 4)} -> {'SLOWER' if slow else 'ok'}")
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
    L = [f"env {h.get('env')} head tree {h.get('tree_sha')} base tree {(obs.get('base') or {}).get('tree_sha')}"]
    for fam in _fams(h):
        arms = h.get(fam) or {}
        for t, r in arms.items():
            rows = r.get("renders") or []
            L.append(f"{fam} {t} ({r.get('tree')}) {r.get('verdict')} rc {r.get('rc')} load {r.get('load_s')} s "
                     f"pick {_pick(r)} walls {_walls(r)} alloc {[x.get('alloc_gib') for x in rows]} "
                     f"reserved {[x.get('reserved_gib') for x in rows]} rss {[x.get('rss_gib') for x in rows]} "
                     f"sha {[str(x.get('sha'))[:12] for x in rows]}")
            seen = {}
            for g in r.get("guards") or []:
                seen.setdefault(f"{g.get('fn')} -> {g.get('res')}", 0)
                seen[f"{g.get('fn')} -> {g.get('res')}"] += 1
            L.append(f"   guards {seen} device {r.get('device_facts')}")
            L.append(f"   rt_env before {r.get('rt_env_before_import')} after core.inference "
                     f"{r.get('rt_env_after_core_inference')} at end {r.get('rt_env_at_end')} "
                     f"nan_log_lines {r.get('nan_in_log')} rt_note {r.get('rt_note_in_log')}")
            if not _ok(r):
                L.append(f"   error {(r.get('error') or '')[:600]}")
        L.append(f"{fam} psnr {h.get(f'{fam}_psnr')}")
        if h.get(f"{fam}_error"):
            L.append(f"{fam}_error {h[f'{fam}_error'][-800:]}")
        L += _family(h, fam)[1]
    return "```\n" + "\n".join(L) + "\n```"
