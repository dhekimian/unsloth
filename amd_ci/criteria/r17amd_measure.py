#!/usr/bin/env python3
"""Criteria for probes/r17amd_probe.py: round 17 batch C measurements on gfx1151 (head tree only).

Regression mode with the base unmeasured: the verdict judges the head alone. Worse = rocKE output outside the bf16
tolerance its own benchmark uses (max abs 0.04 vs fp32) or non-finite, or a W8A8 tile that is not torch.equal to
today's tile. Speed, spills and the attention share are reported here and decided by the reader (kill lines:
rocKE < 1.15x on the op, attention share x gain < 3% of a step; W8A8 Triton 3.8 / no spills / < 3% end to end)."""

from __future__ import annotations

import re

TITLE = "gfx1151 round 17 batch C: rocKE attention vs Studio's, W8A8 tile spills, klein attention share"
MODE = "regression"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "discrete_gpu", "multi_gpu", "windows"]
ATTN = re.compile(r"attn|attention|flash|fmha|softmax|sdpa", re.I)
BF16_TOL = 0.04


def _head(obs: dict) -> dict:
    return obs.get("head") or {}


def _attn_rows(h: dict) -> list:
    return [r for r in ((h.get("attn") or {}).get("shapes") or []) if (r.get("arms") or {}).get("studio", {}).get("ms")]


def gates(obs: dict) -> list:
    h = _head(obs)
    env = h.get("env") or {}
    w = [r for r in ((h.get("w8a8") or {}).get("rows") or []) if r.get("tiles")]
    return [("triton version recorded", bool(env.get("triton_import")), str(env.get("triton_import"))),
            ("attention timed (Studio arm)", bool(_attn_rows(h)), f"{len(_attn_rows(h))} shapes"),
            ("W8A8 tiles compiled", bool(w), f"{len(w)} shapes")]


def share(h: dict) -> dict:
    prof = (h.get("klein") or {}).get("prof") or {}
    rows = prof.get("kernels") or []
    tot = prof.get("device_ms") or 0
    att = [r for r in rows if ATTN.search(r.get("name", ""))]
    ms = sum(r["ms"] for r in att)
    return {"device_ms": tot, "wall_ms": prof.get("wall_ms"), "attn_ms": round(ms, 3),
            "share": round(ms / tot, 4) if tot else None, "names": [r["name"][:90] for r in att][:6]}


def table(obs: dict) -> str:
    h = _head(obs)
    env = h.get("env") or {}
    lines = [f"torch `{env.get('torch')}` hip `{env.get('hip')}` triton `{env.get('triton_import')}` "
             f"(dists: {', '.join(f'{k[5:]} {v}' for k, v in env.items() if k.startswith('dist:'))})", ""]
    a = h.get("attn") or {}
    lines += [f"Studio attention on this GPU: engaged `{a.get('studio_engaged')}`, auto `{a.get('studio_auto_select')}`,"
              f" k/v copy wrapper {a.get('studio_native_contig_kv_wrapper')}; rocKE `{h.get('rocke_sha', '')[:10]}` "
              f"flavor `{a.get('rocke_llvm_flavor')}` {a.get('rocke_error', '')}", "",
              "| shape | studio ms | sdpa_bhsd ms | flash ms | rocke ms | rocke vs best incumbent | rocke max abs | "
              "rocke first call s |", "|---|---|---|---|---|---|---|---|"]
    for r in (a.get("shapes") or []):
        arms = r.get("arms") or {}
        g = lambda n: (arms.get(n) or {}).get("ms", (arms.get(n) or {}).get("error", "-"))  # noqa: E731
        lines.append(f"| {r['label']} H{r['H']} S{r['S']} | {g('studio')} | {g('sdpa_bhsd')} | {g('flash')} | "
                     f"{g('rocke')} | {r.get('rocke_vs_best_incumbent', r.get('rocke_error', r.get('error', '-')))} | "
                     f"{(r.get('acc') or {}).get('rocke', {}).get('max_abs', '-')} | {r.get('rocke_first_call_s', '-')} |")
    w = h.get("w8a8") or {}
    lines += ["", f"W8A8 (triton {w.get('triton')}): today's tile per shape, regs / spills / scratch, best torch.equal "
                  "tile", "", "| shape | today | ms | n_regs | n_spills | vgpr_spill | scratch | best equal | speedup |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in (w.get("rows") or []):
        t = (r.get("tiles") or {}).get(r.get("today")) or {}
        lines.append(f"| {r['label']} {r['M']}x{r['N']}x{r['K']} | {r.get('today')} | {t.get('ms')} | "
                     f"{t.get('n_regs')} | {t.get('n_spills')} | {t.get('vgpr_spill_count')} | "
                     f"{t.get('private_segment_fixed_size', t.get('c_ScratchSize'))} | {r.get('best_equal')} | "
                     f"{r.get('best_speedup', r.get('error', '-'))} |")
    s = share(h)
    k = h.get("klein") or {}
    lines += ["", f"klein default render: verdict {k.get('verdict')} status attention "
                  f"`{(k.get('status') or {}).get('attention_backend')}` quant "
                  f"`{(k.get('status') or {}).get('transformer_quant')}` renders "
                  f"{[(x.get('wall_s'), x.get('denoise_s')) for x in (k.get('renders') or [])]} params {k.get('params')}",
              f"profiled step: device {s['device_ms']} ms, wall {s['wall_ms']} ms, attention {s['attn_ms']} ms = "
              f"share {s['share']} ({s['names']})"]
    return "\n".join(lines)


def head_is_worse(base: dict, head: dict) -> tuple:
    bad = []
    for r in ((head.get("attn") or {}).get("shapes") or []):
        acc = (r.get("acc") or {}).get("rocke")
        if acc and (acc["max_abs"] > BF16_TOL or not acc.get("finite", True)):
            bad.append(f"rocKE {r['label']}: max abs {acc['max_abs']}")
    for r in ((head.get("w8a8") or {}).get("rows") or []):
        for nm, t in (r.get("tiles") or {}).items():
            if t.get("equal_today") is False and nm in ("mm_large", "mm_large_short_k", "mm_small"):
                bad.append(f"W8A8 {r['label']} tile {nm} differs from today's")
    if bad:
        return True, "; ".join(bad[:8])
    return False, "rocKE inside bf16 tolerance where it ran; numbers above (speed is reported, not judged)"
