#!/usr/bin/env python3
"""Criteria for probes/rwd_probe.py (Qwen-Image-2.1 W8A8 run-to-run determinism on gfx1151). Measurement only: arms
are processes of the head tree, nothing is judged between states. Gates prove every process ran on gfx1151 and
recorded per-stage hashes for every render; the table lists, per (resolution, prompt, seed), the distinct image hashes
and, for each process whose image differs from the most common one, the first stage whose hash differs."""

from __future__ import annotations

from collections import Counter

TITLE = "gfx1151: Qwen-Image-2.1 W8A8 per-stage hashes across fresh processes and repeated calls"
MODE = "regression"
NEEDS = ["gpu", "rocm", "windows", "nvidia", "multi_gpu"]


def _procs(obs):
    return ((obs.get("head") or {}).get("procs") or {})


def gates(obs: dict) -> list:
    h = obs.get("head") or {}
    env = h.get("env") or {}
    out = [("gfx1151", str(env.get("arch") or "").startswith("gfx1151"), str(env.get("arch")))]
    procs = _procs(obs)
    want = len([t for t in str((h.get("args") or {}).get("procs") or "").split(",") if t])
    ok = [t for t, r in procs.items() if r.get("verdict") == "ok" and r.get("rc") == 0]
    out.append(("every process ran", want > 0 and len(ok) == want, f"{len(ok)} of {want} ok"))
    hooked = all(r.get("renders") and ((r.get("spec") or {}).get("hooks", True) is not True
                                       or all(x.get("dit") and x.get("te") and x.get("vae_in") for x in r["renders"]))
                 for t, r in procs.items() if t in ok)
    out.append(("per-stage hashes captured (TE, every DiT call, VAE) in every render", bool(ok) and hooked, ""))
    return out


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only (processes of one tree)"


def _first_diff(row, ref):
    if not row.get("te") or not ref.get("te"):
        return "no stage hashes (nohooks)" if row["sha"] != ref["sha"] else "none"
    if not row.get("dit") or not ref.get("dit"):
        if row["te"] != ref["te"]:
            return "text_encoder"
        for i, (c, r) in enumerate(zip(row.get("sched") or [], ref.get("sched") or [])):
            if c != r:
                return f"scheduler step {i} latents"
        if row["vae_in"] != ref["vae_in"]:
            return "vae input"
        return "vae output" if row["vae_out"] != ref["vae_out"] else ("postprocess" if row["sha"] != ref["sha"] else "none")
    if row["te"] != ref["te"]:
        return "text_encoder"
    for i, (c, r) in enumerate(zip(row["dit"], ref["dit"])):
        if c["in"] != r["in"]:
            bad = sorted(k for k in c["in"] if c["in"].get(k) != r["in"].get(k))
            return f"dit call {i} input ({', '.join(bad)[:120]})"
        if c["out"] != r["out"]:
            return f"dit call {i} output (t={c['t']})"
    if row["vae_in"] != ref["vae_in"]:
        return "vae input"
    if row["vae_out"] != ref["vae_out"]:
        return "vae output"
    if row["sha"] != ref["sha"]:
        return "postprocess"
    return "none"


def table(obs: dict) -> str:
    L = []
    groups: dict = {}
    for tag, r in _procs(obs).items():
        sp = r.get("spec") or {}
        w = f'{sp.get("width")} {sp.get("tree", "head")}{"" if sp.get("hooks", True) else " nohooks"}{" env" if sp.get("env") else ""}' 
        for row in r.get("renders") or []:
            groups.setdefault((w, row["prompt"], row["seed"]), []).append((tag, row))
    for key, rows in sorted(groups.items()):
        cnt = Counter(row["sha"] for _, row in rows)
        mode_sha = cnt.most_common(1)[0][0]
        ref = next(row for _, row in rows if row["sha"] == mode_sha)
        L.append(f"{key[0]} prompt {key[1]} seed {key[2]}: {len(cnt)} distinct image(s) "
                 + ", ".join(f"{s[:8]} x{n}" for s, n in cnt.most_common()))
        for tag, row in rows:
            L.append(f"  {tag} render {row['i']}: {row['sha'][:8]} first diff vs mode: {_first_diff(row, ref)}")
    for tag, r in _procs(obs).items():
        reps = r.get("repeats") or {}
        for k, v in reps.items():
            got = v.get("repeats") or []
            uniq = len({str(x) for x in got})
            same = (v.get("in_render") is not None and got and str(got[0]) == str(v.get("in_render")))
            L.append(f"repeat {tag} {k}: {len(got)} runs, {uniq} distinct, first == in-render {same}")
        at = r.get("autotune") or {}
        L.append(f"autotune {tag}: inductor multi-config {len(at.get('inductor') or [])} of "
                 f"{at.get('n_inductor_autotuners')}, triton autotuners {len(at.get('triton') or [])}")
    return "\n".join(L)
