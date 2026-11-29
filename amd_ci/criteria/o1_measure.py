#!/usr/bin/env python3
"""Criteria for probes/o1_probe.py: MiniMax-H3-Image and MiniMax-H3 video through Studio's Auto load on gfx1151
Windows, head state (main tip) only. Nothing is judged between states. Gates prove the job ran on Windows, Studio
imported, and each heavy child finished with a record that names an outcome: a render with an output hash, or a
refusal / exception with its text. A child that hung to its timeout with no outcome fails its gate (that is the Nov 25
'never answered' case, and it is a finding, not a pass). The table carries routes, refusals, timings, hashes, RAM."""
from __future__ import annotations

TITLE = "O1: MiniMax-H3 video and MiniMax-H3-Image, Studio Auto on gfx1151 Windows"
MODE = "regression"
NEEDS = ["windows", "gpu", "rocm", "nvidia", "multi_gpu"]
HEAVY = ("h3img", "h3vid")


def _rec(h: dict, item: str) -> dict:
    return ((h.get(item) or {}).get("record") or {})


def _outcome(r: dict) -> str:
    v = r.get("verdict")
    if v == "ok" and ((r.get("render") or {}).get("png_sha256") or (r.get("render") or {}).get("mp4_sha256")):
        return "rendered"
    if v in ("refused", "error") and r.get("error"):
        return v
    return "none"


def gates(obs: dict) -> list:
    h = obs.get("head") or {}
    items = [x for x in ((h.get("args") or {}).get("items") or "").split(",") if x]
    plat = (h.get("env") or {}).get("platform")
    out = [("ran on Windows", plat == "win32", plat), ("items listed", bool(items), ",".join(items))]
    sm = _rec(h, "smoke")
    if "smoke" in items:
        out.append(("smoke: Studio imports from the head tree", sm.get("verdict") == "ok" and sm.get("tree_ok") is True,
                    f"verdict {sm.get('verdict')} tree_ok {sm.get('tree_ok')} {str(sm.get('traceback'))[-200:]}"))
    for it in HEAVY:
        if it not in items:
            continue
        res = h.get(it) or {}
        r = res.get("record") or {}
        oc = _outcome(r)
        out.append((f"{it}: child finished with an outcome (render, refusal or exception)", oc != "none",
                    f"rc {res.get('rc')} wall {res.get('wall_s')} s outcome {oc} phase {(r.get('phase_log') or [{}])[-1].get('phase') if r.get('phase_log') else None}"))
        out.append((f"{it}: arm imported the head tree", r.get("tree_ok") is True, str(r.get("tree_ok"))))
    return out


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only (head = main tip; outcomes and routes in the table)"


def _row(name: str, res: dict) -> list:
    r = res.get("record") or {}
    L = [f"**{name}**: rc {res.get('rc')}, wall {res.get('wall_s')} s (timeout {res.get('timeout_s')} s), "
         f"outcome {_outcome(r)}, verdict {r.get('verdict')}, stage {r.get('stage')}"]
    L.append(f"  torch {r.get('torch')}")
    if r.get("default_pick"):
        L.append(f"  Studio default pick: {r.get('default_pick')} (load kwargs {r.get('load_kwargs')})")
    for pc in r.get("precheck") or []:
        L.append(f"  precheck {pc.get('repo')} gguf={pc.get('gguf_filename')}: {pc.get('verdict')} {str(pc.get('error') or '')[:600]}")
    if r.get("load_s") is not None:
        L.append(f"  load {r.get('load_s')} s")
    st = r.get("status") or {}
    if st:
        keep = {k: st.get(k) for k in ("engine", "device", "dtype", "model_kind", "gguf_variant", "offload_policy",
                                       "memory_mode", "speed_mode", "attention_backend", "transformer_quant") if k in st}
        L.append(f"  status {keep}")
    if r.get("route"):
        L.append(f"  route {r.get('route')}")
    for row in (r.get("phase_log") or [])[-6:]:
        L.append(f"  load phase {row}")
    if r.get("render_wall_s") is not None:
        L.append(f"  render {r.get('render_wall_s')} s {r.get('render')}")
    if r.get("error"):
        L.append(f"  ERROR {r.get('error')[:1500]}")
    if r.get("traceback"):
        L.append(f"  traceback tail {r.get('traceback')[-800:]}")
    L.append(f"  mem {r.get('mem')} leftovers killed {res.get('leftovers_killed')} children killed {r.get('killed_children')}")
    for ln in (res.get("log_hits") or [])[-25:]:
        L.append(f"  log: {ln[:300]}")
    return L


def table(obs: dict) -> str:
    h = obs.get("head") or {}
    L = [f"env {h.get('env')}", f"args {h.get('args')}"]
    sm = _rec(h, "smoke")
    if sm:
        L.append(f"smoke torch {sm.get('torch')} device_target {sm.get('device_target')} sd.cpp accelerator "
                 f"{sm.get('sd_cpp_install_accelerator')} hw {sm.get('hw')} {sm.get('hw_detect')}")
        L.append(f"smoke defaults { {k: (v or {}).get('pick') for k, v in (sm.get('default_gguf') or {}).items()} }")
        if sm.get("device_target_error"):
            L.append(f"smoke device target error {sm.get('device_target_error')[-600:]}")
    if h.get("stopped"):
        L.append(f"STOPPED: {h.get('stopped')}")
    for it in HEAVY:
        if h.get(it):
            L.extend(_row(it, h[it]))
    return "\n".join(f"- {x}" if x and not x.startswith(("-", " ")) else x for x in L)
