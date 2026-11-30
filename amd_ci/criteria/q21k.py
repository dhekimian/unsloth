#!/usr/bin/env python3
"""Criteria for probes/q21k_probe.py: the merged Qwen-Image-2.1 fused q/k RMSNorm + RoPE + K/V pack kernel (#20362) on
gfx1151. Measurement run: base = #20362's parent (no module, skipped), head = the merge commit. Nothing is judged
between states; the gates prove the per-op step (and the end-to-end arms, when they ran) happened on gfx1151 with
the checkout's own module, and the table carries the result. Rules fixed before the run:

  per-op  ENABLE-CANDIDATE iff some kernel (stock or a HIP variant) is bitwise equal to the eager chain on the shipped
          verdict() probes in bf16 AND fp16, and on every real shape (1024^2, 1328^2, batch 1 and 2, cached prefix and
          prefill) in bf16 with fused calls > 0.
  e2e     report per-step and end-to-end deltas K vs M (median over the two runs of each), the A/A spread (M1 vs M2,
          K1 vs K2), and whether every K render is pixel-identical to the same-index M render; K must show fused
          calls > 0 and M zero, or the e2e is VOID.
"""
from __future__ import annotations

import statistics as st

TITLE = "gfx1151: Qwen-Image-2.1 fused q/k RMSNorm + RoPE + K/V pack (#20362) with the ROCm gate bypassed"
MODE = "regression"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "windows", "nvidia"]


def _head(obs):
    return obs.get("head") or {}


def gates(obs):
    h = _head(obs)
    p = h.get("perop") or {}
    env = p.get("env") or {}
    out = [
        ("head: module present", bool(h.get("module_present")), ""),
        ("head: per-op child ran", p.get("phase") in ("done", "no_bitwise_winner") or bool(p.get("stock")),
         f"rc={h.get('perop_rc')} phase={p.get('phase')} {str(p.get('error'))[-300:]}"),
        ("head: torch is a ROCm build", bool(env.get("hip")), str(env.get("hip"))),
        ("head: gfx1151 visible", "gfx1151" in str(env.get("arch")), str(env.get("arch"))),
        ("head: checkout's own module", "states" in str(env.get("module_file")) and "head" in str(env.get("module_file")),
         str(env.get("module_file"))),
        ("head: norm search ran", len(p.get("norm_search") or []) > 0, str(len(p.get("norm_search") or []))),
    ]
    arms = h.get("arms") or {}
    if arms:
        for tag, r in arms.items():
            q = r.get("qkrope") or {}
            fused = q.get("fused") if isinstance(q, dict) else None
            out.append((f"e2e {tag}: arm ok", r.get("verdict") == "ok" and r.get("rc") == 0,
                        f"rc={r.get('rc')} {str(r.get('error'))[:200]}"))
            if tag.startswith("K"):
                out.append((f"e2e {tag}: fused kernel engaged", bool(fused) and fused > 0, str(q)[:300]))
            else:
                out.append((f"e2e {tag}: kernel off (main)", not fused, str(q)[:300]))
    return out


def _med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return st.median(xs) if xs else None


def _arm_nums(r):
    rows = r.get("renders") or []
    den = [x.get("denoise_s") for x in rows]
    wall = [x.get("wall_s") for x in rows]
    steps = (r.get("params") or {}).get("steps") or 25
    d, w = _med(den), _med(wall)
    return {"s_step": d / steps if d else None, "wall": w, "shas": [x.get("sha") for x in rows]}


def table(obs):
    h = _head(obs)
    p = h.get("perop") or {}
    lines = [f"env: `{p.get('env')}`", f"probe_fusion: {p.get('probe_fusion')}", "",
             "stock kernel (merged source) through the shipped verdict():"]
    for dt, v in (p.get("stock") or {}).items():
        lines.append(f"- {dt}: {v}")
    lines.append(f"- stock launch: `{str(p.get('stock_launch'))[-1500:]}`")
    ns = p.get("norm_search") or []
    exact = [r["name"] for r in ns if all((r.get(d) or {}).get("bad") == 0 for d in ("torch.bfloat16", "torch.float16"))]
    lines += ["", f"norm-only search: {len(ns)} variants, exact in both dtypes: {exact}", "",
              "| variant | bf16 bad / n | fp16 bad / n |", "|---|---|---|"]
    for r in sorted(ns, key = lambda r: ((r.get("torch.bfloat16") or {}).get("bad", 1e18))):
        b, f = r.get("torch.bfloat16") or {}, r.get("torch.float16") or {}
        lines.append(f"| {r['name']} | {b.get('bad', b.get('error'))} / {b.get('n')} | "
                     f"{f.get('bad', f.get('error'))} / {f.get('n')} |")
    lines += ["", "full shipped-check candidates:"]
    for e in p.get("full") or []:
        lines.append(f"- {e['name']} fusion {e['fusion']}: bf16 {e.get('torch.bfloat16')} fp16 {e.get('torch.float16')}")
    lines += ["", f"winner: {p.get('winner')}", f"winner verdict(): {p.get('winner_verdict')}", ""]
    if p.get("shapes"):
        lines += ["| B | S | T | bf16 pack diff q/k/v | bf16 prefill q/k | fp16 pack | fp16 prefill | bf16 calls | "
                  "compiled vs eager | eager ms | compiled ms | fused ms | err q eager / fused |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in p["shapes"]:
            t = r.get("timing") or {}
            e = r.get("err_q") or {}
            lines.append(
                f"| {r['B']} | {r['S']} | {r['T']} | {r.get('torch.bfloat16_pack_bitdiff')} | "
                f"{r.get('torch.bfloat16_prefill_bitdiff')} | {r.get('torch.float16_pack_bitdiff')} | "
                f"{r.get('torch.float16_prefill_bitdiff')} | {r.get('torch.bfloat16_stats')} | "
                f"{r.get('compiled_vs_eager_bitdiff')} | {(t.get('eager') or {}).get('median_ms')} | "
                f"{(t.get('compiled') or {}).get('median_ms', (t.get('compiled') or {}).get('error'))} | "
                f"{(t.get('fused') or {}).get('median_ms')} | "
                f"{(e.get('eager') or {}).get('mean_abs')} / {(e.get('fused') or {}).get('mean_abs')} |")
    if p.get("tune"):
        lines += ["", f"tune best (1024^2 B1, bitwise rows only): {p.get('tune_best')}", "",
                  "| B | S | T | rows | warps | bitdiff | fused median ms | compiled ms | eager ms |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in p["tune"]:
            lines.append(f"| {r['B']} | {r['S']} | {r['T']} | {r['rows']} | {r['warps']} | "
                         f"{r.get('bitdiff', r.get('error'))} | {r.get('median_ms')} | {r.get('compiled_ms')} | "
                         f"{r.get('eager_ms')} |")
    if p.get("fp16_diag") is not None:
        lines += ["", f"fp16 norm misses (total {p.get('fp16_bad_total')}), first rows:"]
        for d in (p.get("fp16_diag") or [])[:20] if isinstance(p.get("fp16_diag"), list) else [p.get("fp16_diag")]:
            lines.append(f"- {d}")
    arms = h.get("arms") or {}
    if arms:
        lines += ["", "| arm | s/step | median wall s | qkrope | sha (12) per prompt |", "|---|---|---|---|---|"]
        for tag, r in arms.items():
            n = _arm_nums(r)
            lines.append(f"| {tag} | {n['s_step']} | {n['wall']} | {r.get('qkrope')} | "
                         f"{[str(s)[:12] for s in n['shas']]} |")
        sc = h.get("scores") or {}
        for pr in sc.get("pairs") or []:
            lines.append(f"- {pr['a']} vs {pr['b']}: n {pr['n']} lpips mean {pr['lpips_mean']} max {pr['lpips_max']} "
                         f"identical {[x.get('identical') for x in pr.get('rows') or []]}")
        if sc.get("error"):
            lines.append(f"- scores error: {sc}")
    elif h.get("e2e_skipped"):
        lines += ["", f"e2e skipped: {h.get('e2e_skipped')}"]
    return "\n".join(lines)


def head_is_worse(base, head):
    p = head.get("perop") or {}
    win = (p.get("winner") or {})
    msg = [f"bitwise winner bf16={bool(win.get('torch.bfloat16'))} fp16={bool(win.get('torch.float16'))}"]
    arms = head.get("arms") or {}
    if arms:
        m = [_arm_nums(r)["s_step"] for t, r in arms.items() if t.startswith("M")]
        k = [_arm_nums(r)["s_step"] for t, r in arms.items() if t.startswith("K")]
        if _med(m) and _med(k):
            msg.append(f"e2e s/step M {_med(m):.4f} K {_med(k):.4f} delta {100 * (_med(k) / _med(m) - 1):+.2f}%")
    return False, "measurement run: " + "; ".join(msg)
