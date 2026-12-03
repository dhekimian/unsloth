#!/usr/bin/env python3
"""Criteria for probes/engines_probe.py: report whether SGLang (diffusion) and vLLM-Omni install,
start and answer one image request on this host. Single-state report, not a differential: the
engines run once at `head`. Every gate below must be observed true; a gate that fails makes the run
INCONCLUSIVE with the observation JSON in the artifact, never a pass."""

from __future__ import annotations

TITLE = "SGLang diffusion and vLLM-Omni on gfx1151: install, serve, one request"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
ENGINES = ("sglang", "vllm_omni")


def _ok(e: dict) -> tuple[bool, bool, bool, str]:
    srv = e.get("server") or {}
    req = srv.get("request") or {}
    gen = bool(req.get("status") == 200 and (req.get("image_bytes") or 0) > 1000)
    return bool(e.get("installed")), bool(srv.get("ready")), gen, str(req)[:200]


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    head = obs.get("head") or {}
    out = [("head: engines probe ran", bool(head.get("ran")), str(head.get("_probe_rc")))]
    for n in ENGINES:
        if n not in (head.get("engines_requested") or ENGINES):
            continue
        e = head.get(n) or {}
        inst, ready, gen, req = _ok(e)
        err = ((e.get("install") or {}).get("tail") or (e.get("import_check") or {}).get("tail") or "")
        out.append((f"{n}: installed", inst, (e.get("versions") and str(e["versions"])[:200]) if inst
                    else err.strip().splitlines()[-1][:200] if err.strip() else str(e)[:200]))
        out.append((f"{n}: server ready", ready, str((e.get("server") or {}).get("ready_secs"))))
        out.append((f"{n}: one image generated", gen, req))
    return out


def table(obs: dict) -> str:
    head = obs.get("head") or {}
    rows = ["| engine | installed | server ready | image | wall s |", "|---|---|---|---|---|"]
    for n in ENGINES:
        if n not in (head.get("engines_requested") or ENGINES):
            rows.append(f"| {n} | not run in this pass | | | |")
            continue
        e = head.get(n) or {}
        inst, ready, gen, _ = _ok(e)
        rows.append(f"| {n} | {inst} | {ready} | {gen} | {e.get('wall_s')} |")
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    # Reached only when every gate held, i.e. both engines generated an image at head.
    return False, "single-state report: every requested engine installed, started and generated one image at head"
