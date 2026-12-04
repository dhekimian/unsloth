#!/usr/bin/env python3
"""Criteria for probes/dec03_probe.py (gfx1151). Every arm runs inside the head step; only the head observation is read.

Item A (H3-Image VAE tile graphs, base vs head = Windows ROCm no-tile-graphs guard). Rules fixed before the run:
  * every vae arm decoded (gate);
  * Windows: head arms capture 0 graphs (else REGRESSION: the guard did not take);
  * Linux: head captures == base captures per arm pair (unchanged);
  * bytes: every head decode equals the same-size, same-index base decode (B1) bit for bit;
  * time: median head decode ms (decodes 3..N, after the race) <= median base * (1 + max(0.03, A/A)).
Item B (Z-Image pitch determinism) is a diagnosis: reported in the table, never judged.
"""

from __future__ import annotations

import os
import statistics as st

# R9700 adaptation: the arch gate reads AMD_CI_EXPECT_ARCH (default gfx1151 = upstream behaviour).
EXPECT_ARCH = os.environ.get("AMD_CI_EXPECT_ARCH", "gfx1151").strip() or "gfx1151"

TITLE = f"{EXPECT_ARCH} dec03: Windows ROCm H3-Image VAE tile graphs (A) + Z-Image pitch determinism diagnosis (B)"
MODE = "regression"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "windows", "nvidia", "multi_gpu"]


def _ok(rec):
    return bool(rec) and rec.get("verdict") == "ok" and rec.get("rc") == 0


def _med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(st.median(xs), 2) if xs else None


def gates(obs: dict) -> list:
    h = obs.get("head") or {}
    env = h.get("env") or {}
    out = [(EXPECT_ARCH, str(env.get("arch") or "").startswith(EXPECT_ARCH), str(env.get("arch"))),
           ("both trees present", bool(h.get("trees_exist")) and all((h.get("trees_exist") or {}).values()),
            str(h.get("trees_exist")))]
    parts = str((h.get("args") or {}).get("parts") or "")
    if "vae" in parts:
        arms = h.get("vae") or {}
        bad = {t: (r.get("error") or "")[:300] for t, r in arms.items() if not _ok(r)}
        out.append(("vae: every arm decoded", bool(arms) and not bad, str(bad or h.get("vae_error"))[:800]))
    if "zimage" in parts and not h.get("zimage_skipped"):
        arms = h.get("zimage") or {}
        bad = {t: (r.get("error") or "")[:300] for t, r in arms.items() if not _ok(r)}
        out.append(("zimage: every arm rendered", bool(arms) and not bad, str(bad or h.get("zimage_error"))[:800]))
    return out


def _vae(h):
    arms = h.get("vae") or {}
    win = h.get("platform") == "win32"
    worse, L = False, []
    if not arms:
        return False, ["vae: not run"]
    b1 = arms.get("B1") or {}
    caps = {t: r.get("captures_total") for t, r in arms.items()}
    hcaps = [c for t, c in caps.items() if t.startswith("H")]
    bcaps = [c for t, c in caps.items() if t.startswith("B")]
    if win and any(c for c in hcaps):
        worse = True
        L.append(f"vae: head captured graphs on Windows {caps}")
    if not win and sorted(hcaps) != sorted(bcaps):
        worse = True
        L.append(f"vae: Linux captures changed {caps}")
    for size, rows in (b1.get("sizes") or {}).items():
        ref = [r.get("sha") for r in rows]
        diff = {t: [i for i, r in enumerate((r_.get("sizes") or {}).get(size) or []) if r.get("sha") != ref[i]]
                for t, r_ in arms.items() if t != "B1"}
        if any(diff[t] for t in diff if t.startswith("H")):
            worse = True
            L.append(f"vae {size}: head bytes differ from B1 at decodes {diff}")
        meds = {t: _med([r.get("ms") for r in ((r_.get("sizes") or {}).get(size) or [])[2:]]) for t, r_ in arms.items()}
        bm = [m for t, m in meds.items() if t.startswith("B") and m]
        hm = [m for t, m in meds.items() if t.startswith("H") and m]
        aa = max([max(x) / min(x) - 1 for x in (bm, hm) if len(x) >= 2] or [0.0])
        tol = max(0.03, aa)
        bmed, hmed = _med(bm), _med(hm)
        slow = bool(bmed and hmed and hmed > bmed * (1 + tol))
        worse |= slow
        L.append(f"vae {size}: median ms per arm {meds} -> head/base {round(hmed / bmed, 4) if bmed and hmed else None}"
                 f" tol {round(tol, 4)} {'SLOWER' if slow else 'ok'}; bytes vs B1 differ at {diff}")
    L.append(f"vae: captures per arm {caps}, replays {({t: r.get('replays_total') for t, r in arms.items()})}")
    return worse, L


def head_is_worse(base: dict, head: dict) -> tuple:
    w, L = _vae(head)
    return w, " ; ".join(L)


def table(obs: dict) -> str:
    h = obs.get("head") or {}
    L = [f"env {h.get('env')} platform {h.get('platform')} head {h.get('tree_sha')} base {h.get('base_sha')}"]
    for t, r in (h.get("vae") or {}).items():
        L.append(f"vae {t} ({r.get('tree')}) {r.get('verdict')} rc {r.get('rc')} guard {r.get('has_windows_rocm_guard')}"
                 f" arms {r.get('graph_arms')} levers {r.get('levers')} captures {r.get('captures_total')} replays "
                 f"{r.get('replays_total')} reserved {r.get('reserved_gib')}")
        for size, rows in (r.get("sizes") or {}).items():
            L.append(f"   {size}: ms {[x.get('ms') for x in rows]} caps {[x.get('captures') for x in rows]} sha "
                     f"{[str(x.get('sha'))[:10] for x in rows]} last {(rows[-1].get('stats') if rows else None)}")
        if not _ok(r):
            L.append(f"   error {(r.get('error') or '')[:500]}")
    for t, r in (h.get("zimage") or {}).items():
        rows = (r.get("warm") or []) + (r.get("renders") or []) + (r.get("repeat") or [])
        L.append(f"zimage {t} {r.get('verdict')} rc {r.get('rc')} fill {r.get('pad_fill')} pitch_env {r.get('pitch_env')}"
                 f" optims {(r.get('status_end') or {}).get('speed_optims')} recompiles {r.get('recompile_lines')}"
                 f" den {[x.get('denoise_s') for x in rows]} sha {[str(x.get('sha'))[:10] for x in rows]}")
        L.append(f"   integrity {r.get('integrity')}")
        cn = r.get("cache_new") or {}
        L.append(f"   cache_new n {cn.get('n_new')} by_ext {cn.get('by_ext')} best_configs {len(cn.get('best_configs') or {})}"
                 f" tunableop {r.get('tunableop_env')} tuned_rows {r.get('tuned_rows')}")
        g = r.get("gemm") or {}
        L.append(f"   gemm blas {g.get('blas')} tunable {g.get('tunable')} layers "
                 f"{[(x.get('N'), x.get('K'), x.get('ld'), (x.get('M4128') or {}).get('sha'), (x.get('M4128') or {}).get('repeat_unequal'), (x.get('M4128') or {}).get('contig_equal'), (x.get('M4128') or {}).get('thread_equal')) for x in g.get('layers') or []]}")
        steps = (r.get("diag") or {}).get("steps") or []
        L.append(f"   steps {[(s.get('render'), s.get('steps')) for s in steps]}")
        L.append(f"   pitch {(r.get('pitch') or {}).get('stats')}")
        if not _ok(r):
            L.append(f"   error {(r.get('error') or '')[:500]}")
    if h.get("zimage_psnr") is not None:
        L.append(f"zimage psnr {h.get('zimage_psnr')}")
    for k in ("vae_error", "zimage_error", "zimage_skipped"):
        if h.get(k):
            L.append(f"{k}: {str(h[k])[-1200:]}")
    L += _vae(h)[1]
    return "```\n" + "\n".join(L) + "\n```"
