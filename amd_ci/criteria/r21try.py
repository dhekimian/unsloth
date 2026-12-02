#!/usr/bin/env python3
"""Criteria: round-21 TRY items on gfx1151 (judges probes/r21try_probe.py).

base_shows_defect: in the base tree the tiny LTX-2.5 cell binds no RMSNorm to F.rms_norm on a video load (item A) and
the LTX-2.x fused q/k RoPE processors refuse to install on this ROCm torch (item B).
head_is_fixed: both engage in the head tree, every arm's output is finite, and each item clears its kill line:
  A (rms): eager LTX-2.5 forward gain >= 2% and above the A/A band.
  B (qk):  eager LTX-2.5 forward gain >= 3% and above the A/A band, and the LTX kernel passes its float64 oracle on
           every shape / dtype case with the negative control caught. (The H3 kernel stays CUDA only; its q/k chain
           share of an eager H3-Image forward is reported, kill line 4%.)
Gain = 1 - median(item arm medians) / median(base arm medians); A/A band = the largest |first base / last base - 1| of
any ABBA round. Output drift is reported as rel L2 / PSNR vs the first base arm (synthetic weights: no LPIPS)."""

from __future__ import annotations

import statistics

TITLE = "gfx1151: LTX-2.5 F.rms_norm on video (A) + fused q/k norm RoPE on ROCm (B), ABBA x3 (exclusive GPU)"
MODE = "differential"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "discrete_gpu", "windows", "multi_gpu"]
KILL = {"rms": 0.02, "qk": 0.03}
H3_SHARE_MIN = 0.04


def _states(obs: dict) -> dict:
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _rms_engaged(cell: dict) -> bool:
    return bool(cell) and not cell.get("error") and (cell.get("rms_fast_bound") or 0) > 0


def _qk_engaged(cell: dict) -> bool:
    return bool(cell) and not cell.get("error") and ((cell.get("install") or {}).get("ltx2_fused_qk_rope") or 0) > 0


def stats(res: dict, item: str) -> dict:
    base = [r["median_s"] for r in res.get("runs", []) if r.get("arm") == "base" and r.get("median_s")]
    head = [r["median_s"] for r in res.get("runs", []) if r.get("arm") == item and r.get("median_s")]
    out = {"n_base": len(base), "n_item": len(head)}
    if not base or not head:
        return out
    mb, mh = statistics.median(base), statistics.median(head)
    aa = 0.0
    rounds: dict = {}
    for r in res["runs"]:
        if r.get("arm") == "base" and r.get("median_s"):
            rounds.setdefault(r["round"], []).append(r["median_s"])
    for v in rounds.values():
        if len(v) == 2:
            aa = max(aa, abs(v[0] / v[1] - 1))
    out.update(base_median = mb, item_median = mh, gain = 1 - mh / mb, aa = aa,
               base_range = (min(base), max(base)), item_range = (min(head), max(head)))
    return out


def gates(obs: dict) -> list:
    st = _states(obs)
    out = [("runner is gfx1151 in every state", all(v.get("arch") == "gfx1151" for v in st.values()),
            str({k: v.get("arch") for k, v in st.items()}))]
    errs = {}
    for name, v in st.items():
        for item, cell in (v.get("engage") or {}).items():
            if cell.get("error") or cell.get("rc"):
                errs[f"{name}/engage/{item}"] = (cell.get("error") or cell.get("stderr_tail") or "")[-300:]
        for item, res in (v.get("abba") or {}).items():
            for r in res.get("runs", []):
                if r.get("error") or r.get("rc") or not r.get("median_s"):
                    errs[f"{name}/{item}/r{r.get('round')}/{r.get('arm')}"] = (r.get("error") or r.get("stderr_tail") or "")[-300:]
    out.append(("every engagement cell and ABBA arm ran", not errs, str(errs)[:1500]))
    head = st.get("head", {})
    out.append(("head ran an ABBA for every item", set(head.get("abba", {})) == set(head.get("items", [])), ""))
    out.append(("head = base + exactly the items' files", bool(head.get("changed_matches_items")),
                str(head.get("changed_core_files"))))
    return out


def table(obs: dict) -> str:
    rows = ["| state | item | arm | round | median s/fwd | finite | engaged |", "|---|---|---|---|---|---|---|"]
    for name, v in _states(obs).items():
        for item, cell in (v.get("engage") or {}).items():
            eng = _rms_engaged(cell) if item == "rms" else _qk_engaged(cell)
            rows.append(f"| {name} | {item} | tiny cell | - | {cell.get('median_s')} | {cell.get('finite')} | {eng} |")
        for item, res in (v.get("abba") or {}).items():
            for r in res.get("runs", []):
                eng = (r.get("rms_fast_bound") if item == "rms" else (r.get("install") or {}).get("ltx2_fused_qk_rope"))
                rows.append(f"| {name} | {item} | {r.get('arm')} | {r.get('round')} | {r.get('median_s')} | "
                            f"{r.get('finite')} | {eng} |")
            s = stats(res, item)
            if "gain" in s:
                rows.append(f"| {name} | {item} | **gain** | | {s['gain']:+.4f} (base {s['base_median']:.4f}, item "
                            f"{s['item_median']:.4f}, A/A {s['aa']:.4f}, kill < {KILL[item]}) | | |")
            worst = max(((c.get("rel_l2") or 0.0) for t, c in res.get("cmp", {}).items() if t.endswith(item)),
                        default = None)
            aa_cmp = [c.get("equal") for t, c in res.get("cmp", {}).items() if t.endswith("_base")]
            rows.append(f"| {name} | {item} | output vs first base | | worst rel L2 {worst} ; base arms equal {aa_cmp} | | |")
        lo = v.get("ltx_oracle")
        if lo:
            rows.append(f"| {name} | qk | LTX kernel vs fp64 | | {lo.get('summary')} rocm_refused={lo.get('rocm_refused')} "
                        f"err={(lo.get('error') or '')[-200:]} | | |")
        h3 = v.get("h3")
        if h3:
            rows.append(f"| {name} | qk | H3-Image share | | {h3.get('share')} (fwd {h3.get('fwd_median_s')} s, "
                        f"seq {h3.get('seq')}, procs {h3.get('processor')}, levers {h3.get('main_levers')}) | | |")
            rows.append(f"| {name} | qk | H3 Triton | | ok={h3.get('triton_ok')} verdict={h3.get('verdict_eager')} "
                        f"real-shape ms={h3.get('real_shape_ms')} forced-ROCm check={h3.get('forced_rocm_verdict')} err={(h3.get('error') or '')[-200:]} | | |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    eng = base.get("engage") or {}
    ok = True
    if "rms" in eng:
        ok &= not eng["rms"].get("error") and eng["rms"].get("rms_fast_bound") == 0
    if "qk" in eng:
        ok &= not eng["qk"].get("error") and not _qk_engaged(eng["qk"])
    return bool(eng) and ok


def item_passes(head: dict, item: str) -> bool:
    res = (head.get("abba") or {}).get(item) or {}
    s = stats(res, item)
    if "gain" not in s or any(not r.get("finite") for r in res.get("runs", [])):
        return False
    if s["gain"] < KILL[item] or s["gain"] <= s["aa"]:
        return False
    if item == "qk":
        o = (head.get("ltx_oracle") or {}).get("summary") or {}
        if not o.get("n") or o.get("passed") != o["n"] or o.get("negative_control_caught") != o["n"]:
            return False
    return True


def head_is_fixed(head: dict) -> bool:
    eng = head.get("engage") or {}
    if "rms" in eng and not _rms_engaged(eng["rms"]):
        return False
    if "qk" in eng and not _qk_engaged(eng["qk"]):
        return False
    return all(item_passes(head, item) for item in head.get("items", []))
