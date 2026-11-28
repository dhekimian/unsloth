#!/usr/bin/env python3
"""Criteria for probes/ri8t_probe.py (Triton INT8 GEMM tile race, RDNA W8A8, gfx1151). Arms differ by tree / env
inside the head step, so nothing is judged between states: the gates prove every requested item ran on gfx1151 with
its arms and engagement counters; the verdict lines (rules fixed before the run) are computed from the observations.

Rules:
  bench  per shape: today's tile, the best bit-identical swept tile, comfy-kitchen #338 (Linux), ms + TOPS; today's
         output must equal the fp64 oracle (int64-exact accumulation, same fp32 epilogue order) or the item is VOID.
  q21    end-to-end speedup = median render wall of the B (base) arms / median of the T or H arms; A/A = spread of the
         B arms (max/min - 1). KILL when speedup < 1.05; every T / H render must be byte-identical to the same-index
         B render (sha), and the raced tile must have served calls (> 0) or the arm is VOID.
  klein, krea  NO_REGRESSION when the H median wall <= B median * (1 + max(0.01, A/A)) and every H render is
         byte-identical to its B render.
"""

from __future__ import annotations

import statistics as st

TITLE = "gfx1151: Triton INT8 GEMM tile race for the RDNA W8A8 path (bench + Qwen-Image-2.1 / klein / Krea-2 e2e)"
MODE = "regression"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "windows", "nvidia", "multi_gpu"]


def _ok(rec):
    return bool(rec) and rec.get("verdict") == "ok" and rec.get("rc") == 0


def _med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(st.median(xs), 3) if xs else None


def _walls(rec, key = "wall_s"):
    return [r.get(key) for r in (rec or {}).get("renders") or []]


def _tile_calls(rec):
    tr = rec.get("triton_race") or {}
    if tr.get("installed"):
        return int(tr.get("tile_calls") or 0)
    race = rec.get("w8a8_race") or {}
    return int(race.get("tile_calls") or 0)


def _items(head):
    return [x for x in str((head.get("args") or {}).get("items") or "").split(",") if x]


def gates(obs: dict) -> list:
    h = obs.get("head") or {}
    env = h.get("env") or {}
    out = [("gfx1151", str(env.get("arch") or "").startswith("gfx1151"), str(env.get("arch")))]
    for item in _items(h):
        if item == "smoke":
            out.append(("smoke pytest", bool(h.get("smoke_ok")), f"rc {(h.get('smoke_pytest') or {}).get('rc')}"))
            pre = h.get("pre_existing")
            if pre:
                out.append(("deselected tests fail alike on base and head (pre-existing)",
                            pre["base"].get("rc") == pre["head"].get("rc"),
                            f"base rc {pre['base'].get('rc')} head rc {pre['head'].get('rc')}"))
        elif item == "oracle":
            o = h.get("oracle") or {}
            rows = ((o.get("results.json") or {}).get("rows") or []) if isinstance(o.get("results.json"), dict) else []
            out.append(("kernel oracle (every race tile == today's tile, vs fp64)", o.get("rc") == 0 and bool(rows),
                        f"rc {o.get('rc')} rows {len(rows)}"))
        elif item == "stress":
            rows = ((h.get("stress") or {}).get("rows") or [])
            out.append(("stress ran", bool(rows) and all(r.get("launches", 0) > 0 for r in rows),
                        f"{len(rows)} rows, {sum(r.get('launches', 0) for r in rows)} launches"))
        elif item == "bench":
            rows = ((h.get("bench") or {}).get("rows") or [])
            out.append(("bench shapes", len(rows) >= 8, str(len(rows))))
            out.append(("today == fp64 oracle", bool(rows) and all(r.get("today_vs_oracle_equal") for r in rows),
                        str([r.get("today_vs_oracle_equal") for r in rows])))
        else:
            arms = h.get(item) or {}
            ok = [t for t, r in arms.items() if _ok(r)]
            out.append((f"{item} arms ok", bool(arms) and len(ok) == len(arms), f"{len(ok)} of {len(arms)} "
                        + str({t: r.get("error") for t, r in arms.items() if not _ok(r)})[:300]))
            if item == "q21":
                raced = "TF" if h.get("platform") == "win32" else "TFH"
                calls = [_tile_calls(r) for t, r in arms.items() if t[0] in raced]
                out.append(("q21 raced tile engaged", bool(calls) and all(c > 0 for c in calls), str(calls)))
                if h.get("platform") == "win32":
                    dflt = [_tile_calls(r) for t, r in arms.items() if t[0] == "H"]
                    if dflt:
                        out.append(("q21 Windows default keeps today's tiles", all(c == 0 for c in dflt), str(dflt)))
                off = [_tile_calls(r) for t, r in arms.items() if t[0] == "N"]
                if off:
                    out.append(("q21 kill switch: no raced tile", all(c == 0 for c in off), str(off)))
    return out


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only (arms differ by tree / env inside the head step)"


def _bench(h, L):
    b = h.get("bench") or {}
    rows = b.get("rows") or []
    if not rows:
        return
    L.append(f"bench env {b.get('env')} kitchen_build {h.get('kern_build')}")
    L.append("| family | M x N x K | today tile | today ms | best tile | best ms | kitchen ms | best/today | "
             "kitchen/today | best equal |")
    for r in rows:
        t, bm, km = r.get("today_ms"), r.get("best_ms"), r.get("kitchen_ms")
        L.append(f"| {r['family']} | {r['m']}x{r['n']}x{r['k']} | {r.get('today_cfg')} | {t} | {r.get('best_tile')} | "
                 f"{bm} | {km} | {round(bm / t, 3) if bm and t else None} | {round(km / t, 3) if km and t else None} | "
                 f"{(r.get('equal') or {}).get(r.get('best_tile'))} |")
    for r in rows:
        L.append(f"  {r['family']} {r['m']}x{r['n']}x{r['k']} final_ms {r.get('final_ms')} failed {len(r.get('failed') or [])}")


def _speed(h, fam, L, kill = None, xs = "TH"):
    arms = h.get(fam) or {}
    if not arms:
        return
    for t, r in arms.items():
        race = (r.get("triton_race") or {}).get("keys") or (r.get("w8a8_race") or {}).get("keys") or {}
        picks = {k: v.get("pick") for k, v in race.items()} if isinstance(race, dict) else race
        L.append(f"{fam} {t} ({r.get('tree')}, env {r.get('env')}): walls {_walls(r)} denoise {_walls(r, 'denoise_s')} "
                 f"tile_calls {_tile_calls(r)} picks {picks}")
    b = [w for t, r in arms.items() if t.startswith("B") for w in _walls(r)]
    bmeds = [_med(_walls(r)) for t, r in arms.items() if t.startswith("B")]
    x = [w for t, r in arms.items() if t[0] in xs for w in _walls(r)]
    bm, xm = _med(b), _med(x)
    bmeds = [v for v in bmeds if v]
    aa = round(max(bmeds) / min(bmeds) - 1, 4) if len(bmeds) >= 2 else None
    shas = h.get(f"{fam}_shas") or {}
    ref = {i: s for t, ss in shas.items() if t.startswith("B") for i, s in enumerate(ss)}
    same = [s == ref.get(i) for t, ss in shas.items() if t[0] in xs for i, s in enumerate(ss)]
    bsame = [s == ref.get(i) for t, ss in shas.items() if t.startswith("B") for i, s in enumerate(ss)]
    L.append(f"{fam} arms {xs}: base renders identical across B arms {all(bsame)}")
    ident = bool(same) and all(same)
    if not bm or not xm:
        L.append(f"VERDICT {fam}: VOID (no walls)")
        return
    ratio = round(bm / xm, 4)
    if kill is not None:
        word = "KEEP" if ratio >= kill and ident else "KILL"
        L.append(f"VERDICT {fam} [{xs}]: {word} speedup {ratio}x (B median {bm} s vs T/H median {xm} s; A/A {aa}; "
                 f"kill below {kill}x) byte-identical renders {ident} {same}")
    else:
        tol = max(0.01, aa or 0.0)
        word = "NO_REGRESSION" if xm <= bm * (1 + tol) and ident else "REGRESSION"
        L.append(f"VERDICT {fam} [{xs}]: {word} {xs} median {xm} s vs B median {bm} s (ratio {ratio}x, tolerance {tol}) "
                 f"byte-identical renders {ident} {same}")


def _stress(h, L):
    rows = ((h.get("stress") or {}).get("rows") or [])
    if not rows:
        return
    L.append("| stress M x N x K | tile | today's | launches | mismatches | first |")
    for r in rows:
        L.append(f"| {r['m']}x{r['n']}x{r['k']} | {r['tile']} | {r['today']} | {r['launches']} | {r['mismatches']} | "
                 f"{(r.get('first') or [None])[0]} {r.get('error') or ''} |")


def table(obs: dict) -> str:
    h = obs.get("head") or {}
    L = []
    _bench(h, L)
    _stress(h, L)
    if h.get("platform") == "win32":
        _speed(h, "q21", L, kill = 1.05, xs = "TF")
        _speed(h, "q21", L, xs = "H")
    else:
        _speed(h, "q21", L, kill = 1.05)
    _speed(h, "klein", L)
    _speed(h, "krea", L)
    o = h.get("oracle") or {}
    if o.get("report_md"):
        L.append("kernel oracle:")
        L.append(o["report_md"][-6000:])
    if h.get("smoke_pytest"):
        L.append("smoke: " + h["smoke_pytest"]["tail"][-600:])
    for side, r in (h.get("pre_existing") or {}).items():
        L.append(f"pre-existing on {side}: rc {r.get('rc')} " + r.get("tail", "")[-400:])
    for k in ("oracle_error", "bench_error", "q21_error", "klein_error", "krea_error"):
        if h.get(k):
            L.append(f"{k}: {str(h[k])[-800:]}")
    return "```\n" + "\n".join(L) + "\n```"
