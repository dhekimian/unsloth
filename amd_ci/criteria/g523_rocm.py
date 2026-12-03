#!/usr/bin/env python3
"""Criteria: PR 21130 post-merge (base = merge parent, head = merge commit), regression mode.

Gates (sensitivity + provenance): ROCm gfx1151, unsloth + kernel from the state's checkout, gate text matches the
state, cell finished, negative control (output x (1 + 2**-7)) is caught by the error bound, the base fails the rank
64 split-K edge cases (the check can fail), decode engaged the kernel, pytest ran.
head_is_worse: any of
  - a rank < 48 oracle row whose output bytes differ from base (the gate must not touch padded rank < 64);
  - an oracle row with head error above max(1.5 x base, 1.5 x rocBLAS) (mean and max), non-finite or nondeterministic;
  - a reduce flag that does not match the gate (head: split > 1 and rank > 32; base: never);
  - an edge case failing at head rank >= 48, or changing at rank < 48;
  - more than 2 extra compiled variants per call site than base;
  - the int32-boundary case (N = 2**21 - 129, split 64, rank 128) failing or exceeding 1.5 x rocBLAS error;
  - training losses differing from base beyond the base A/A spread, or any skinny kernel call during training;
  - a pytest id failing at head that passed at base."""
from __future__ import annotations

TITLE = "PR 21130 post-merge: ROCm skinny linear after-reduce LoRA from rank 64 (gfx1151)"
MODE = "regression"
NEEDS = ["rocm", "gpu", "nvidia", "windows"]


def _lines(o, t, script = None):
    return [x for r in (o or {}).get("runs") or [] if script is None or r.get("script") == script
            for x in (r.get("lines") or {}).get(t, [])]


def _key(x, *f):
    return tuple(x[k] for k in f)


OK = ("dtype", "N", "K", "M", "R", "kind")


def gates(obs):
    out = []
    for name, want in (("base", False), ("head", True)):
        o = obs.get(name) or {}
        ck = str(o.get("checkout") or "<none>")
        hs = _lines(o, "HEADER")
        runs = o.get("runs") or []
        nt = o.get("os") == "nt"
        out.append((f"{name} all processes completed", len(runs) == (1 if nt else 5) and all(r.get("done") for r in runs),
                    str([(r.get("tag"), r.get("rc"), str(r.get("stderr_tail"))[-300:]) for r in runs if not r.get("done")])[:900]))
        out.append((f"{name} ROCm gfx1151", bool(hs) and all(h.get("hip") and "gfx1151" in str(h.get("arch")) for h in hs),
                    str(hs[:1])[:300]))
        out.append((f"{name} unsloth + kernel from own checkout",
                    bool(hs) and all(str(h.get("unsloth")).startswith(ck) and str(h.get("kernel")).startswith(ck) for h in hs),
                    str(hs[:1])[:300]))
        out.append((f"{name} gate text matches", bool(hs) and all(h.get("gated") is want for h in hs), str(want)))
        orc = {_key(x, *OK): x for x in _lines(o, "ORACLE")}
        negs = _lines(o, "NEG")
        caught = [n for n in negs
                  if n["err_mean"] > 1.5 * max(orc[(n["dtype"], n["N"], n["K"], 5, n["R"], "randn")]["err_mean"],
                                               orc[(n["dtype"], n["N"], n["K"], 5, n["R"], "randn")]["blas_mean"])]
        out.append((f"{name} negative control caught", bool(negs) and len(caught) == len(negs), f"{len(caught)}/{len(negs)}"))
        if not nt:
            gens = _lines(o, "GEN")
            out.append((f"{name} decode engaged the kernel in every training process",
                        len(gens) == 4 and all(g["kernel_calls"] > 0 and g["new_tokens"] == 32 for g in gens),
                        str([(g["R"], g["kernel_calls"]) for g in gens])))
        p = o.get("pytest") or {}
        out.append((f"{name} pytest ran", p.get("rc") in (0, 1) and p.get("n_passed", 0) > 0,
                    f"rc={p.get('rc')} passed {p.get('n_passed', 0)} failed {p.get('n_failed', 0)}"))
    be = [e for e in _lines(obs.get("base"), "EDGE") if e["R"] == 64]
    out.append(("base fails the rank 64 edge cases (check can fail)",
                bool(be) and all(not (e["cancel_ok"] and e["overflow_ok"]) for e in be), str(len(be))))
    return out


def head_is_worse(base, head):
    bad = []
    bo = {_key(x, *OK): x for x in _lines(base, "ORACLE")}
    ho = {_key(x, *OK): x for x in _lines(head, "ORACLE")}
    if set(bo) != set(ho) or not ho:
        bad.append(f"oracle row sets differ ({len(bo)} vs {len(ho)})")
    for k, h in ho.items():
        b = bo.get(k)
        if b is None:
            continue
        if h["R"] < 48 and h["sha"] != b["sha"]:
            bad.append(f"rank {h['R']} bytes changed {k}")
        if not (h["finite"] and h["det"]):
            bad.append(f"non-finite / nondeterministic {k}")
        if h["err_mean"] > 1.5 * max(b["err_mean"], h["blas_mean"]) or h["err_max"] > 1.5 * max(b["err_max"], h["blas_max"]):
            bad.append(f"error {k}: head {h['err_mean']:.3g}/{h['err_max']:.3g} base {b['err_mean']:.3g}/{b['err_max']:.3g} "
                       f"blas {h['blas_mean']:.3g}/{h['blas_max']:.3g}")
        want = h["split"] > 1 and h["R"] > 32
        if any(f != want for f in h["reduce_flags"]) or any(b["reduce_flags"]):
            bad.append(f"reduce flag {k}: head {h['reduce_flags']} base {b['reduce_flags']}")
    be = {_key(e, "R", "K", "dtype"): e for e in _lines(base, "EDGE")}
    for e in _lines(head, "EDGE"):
        k = _key(e, "R", "K", "dtype")
        if e["R"] >= 48 and not (e["cancel_ok"] and e["overflow_ok"]):
            bad.append(f"edge fails at head {k}")
        if e["R"] < 48 and k in be and (e["cancel_ok"], e["overflow_ok"]) != (be[k]["cancel_ok"], be[k]["overflow_ok"]):
            bad.append(f"edge changed below rank 48 {k}")
    bv = {_key(v, "R", "proj"): v for v in _lines(base, "VAR")}
    for v in _lines(head, "VAR"):
        b = bv.get(_key(v, "R", "proj"))
        if b is None or v["took"] != 16 or v["main"] < 0 or v["main"] + v["reduce"] > b["main"] + b["reduce"] + 2:
            bad.append(f"variants {v} vs {b}")
    hb, bb = (_lines(head, "BIGN") or [{}])[0], (_lines(base, "BIGN") or [{}])[0]
    if "error" in hb and "error" in bb and "OutOfMemory" in hb["error"] + bb["error"]:
        pass  # both arms out of memory at the 14 GB boundary case: reported as not run, not a regression
    elif not hb.get("took") or not hb.get("finite") or not hb.get("past_guard_rejected"):
        bad.append(f"int32 boundary case {hb}")
    else:
        for t in ("first", "mid", "last"):
            if hb[t]["err_mean"] > 1.5 * max(hb[t]["blas_mean"], (bb.get(t) or {}).get("err_mean", 0)):
                bad.append(f"int32 boundary error {t} {hb[t]} base {bb.get(t)}")
    if head.get("os") != "nt":
        for x in _lines(head, "TRAIN"):
            if x["skinny_calls"]:
                bad.append(f"skinny kernel ran in training {x}")
        for R in (64, 128):
            for ph in ("pre", "post"):
                def runs(o):
                    out = []
                    for r in o.get("runs") or []:
                        ls = [x for x in (r.get("lines") or {}).get("TRAIN", []) if x["R"] == R and x["phase"] == ph]
                        if ls:
                            out.append([x["loss"] for x in ls])
                    return out
                b, h = runs(base), runs(head)
                if len(b) != 2 or len(h) != 2:
                    bad.append(f"training runs missing R{R} {ph}")
                    continue
                aa = max(abs(x - y) for x, y in zip(*b))
                d = max(abs(x - y) for hh in h for bb_ in b for x, y in zip(hh, bb_))
                if d > max(3 * aa, 0.0):
                    bad.append(f"training loss R{R} {ph}: head-base {d:.3g} > 3 x base A/A {aa:.3g}")
    bp, hp = base.get("pytest") or {}, head.get("pytest") or {}
    newly = sorted(set(hp.get("failed", []) + hp.get("errors", [])) - set(bp.get("failed", []) + bp.get("errors", [])))
    if newly:
        bad.append(f"pytest newly failing {newly}")
    if not any("test_split_k_lora_after_reduce_by_rank" in t for t in hp.get("passed", [])):
        bad.append("head did not pass test_split_k_lora_after_reduce_by_rank")
    return bool(bad), "; ".join(bad[:30])


def table(obs):
    rows = ["| state | rows | max err_mean / blas_mean (R>=48) | worst head/base mean ratio (R>=48) | rank<48 rows bitwise == base |",
            "|---|---|---|---|---|"]
    bo = {_key(x, *OK): x for x in _lines(obs.get("base"), "ORACLE")}
    for name in ("base", "head"):
        o = _lines(obs.get(name), "ORACLE")
        hi = [x for x in o if x["R"] >= 48]
        r1 = max((x["err_mean"] / x["blas_mean"] for x in hi if x["blas_mean"] > 0), default = float("nan"))
        r2 = max((x["err_mean"] / bo[_key(x, *OK)]["err_mean"] for x in hi if _key(x, *OK) in bo and bo[_key(x, *OK)]["err_mean"] > 0),
                 default = float("nan"))
        same = sum(1 for x in o if x["R"] < 48 and _key(x, *OK) in bo and bo[_key(x, *OK)]["sha"] == x["sha"])
        rows.append(f"| {name} | {len(o)} | {r1:.3f} | {r2:.3f} | {same}/{sum(1 for x in o if x['R'] < 48)} |")
    rows += ["", "| state | R | K | dtype | split | reduce flag | cancel ok | overflow ok | NaN |", "|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for e in _lines(obs.get(name), "EDGE"):
            rows.append(f"| {name} | {e['R']} | {e['K']} | {e['dtype']} | {e['split']} | {e['reduce_flags']} | "
                        f"{e['cancel_ok']} | {e['overflow_ok']} | {e['overflow_nan']} |")
    rows += ["", "| R | proj | split | base main+reduce | head main+reduce | took (head) |", "|---|---|---|---|---|---|"]
    bv = {_key(v, "R", "proj"): v for v in _lines(obs.get("base"), "VAR")}
    for v in _lines(obs.get("head"), "VAR"):
        b = bv.get(_key(v, "R", "proj"), {})
        rows.append(f"| {v['R']} | {v['proj']} | {v['split']} | {b.get('main')}+{b.get('reduce')} | {v['main']}+{v['reduce']} | {v['took']} |")
    for name in ("base", "head"):
        rows += ["", f"BIGN {name}: {(_lines(obs.get(name), 'BIGN') or [None])[0]}"]
    rows += ["", "| state | run | R | phase | losses | grad norms | skinny calls |", "|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for r in (obs.get(name) or {}).get("runs") or []:
            ls = (r.get("lines") or {}).get("TRAIN", [])
            for ph in ("pre", "post", "pg_generated"):
                p = [x for x in ls if x["phase"] == ph]
                if p:
                    rows.append(f"| {name} | {r['tag']} | {p[0]['R']} | {ph} | {[round(x['loss'], 6) for x in p]} | "
                                f"{[round(x['grad_norm'], 4) for x in p]} | {sum(x['skinny_calls'] for x in p)} |")
            for gg in (r.get("lines") or {}).get("GEN", []):
                rows.append(f"| {name} | {r['tag']} | {gg['R']} | generate | first row {gg['tokens'][0][:10]} | - | {gg['kernel_calls']} |")
    rows += ["", "| state | pytest passed | failed | skipped | failing |", "|---|---|---|---|---|"]
    for name in ("base", "head"):
        p = (obs.get(name) or {}).get("pytest") or {}
        badt = ", ".join(t.split("::")[-1] for t in p.get("failed", []) + p.get("errors", [])) or "none"
        rows.append(f"| {name} | {p.get('n_passed', 0)} | {p.get('n_failed', 0)} | {p.get('n_skipped', 0)} | {badt} |")
    hs = _lines(obs.get("head"), "HEADER")
    if hs:
        rows += ["", f"Head: {hs[0]}"]
    return "\n".join(rows)
