#!/usr/bin/env python3
"""Criteria for probes/h3vk_probe.py at H3's largest preset (1024x1024 x 345 frames, 1 step) on gfx1151 Windows.
Base = main (upstream ROCm sd.cpp build), head = PR #20259 (the mirror's Vulkan build). Windows has no GTT reading, so
the question is whether the head's Vulkan path runs out of shared memory (device lost / OOM) where base does not.
Regression: head did not render while base did. Both failing alike is pre-existing and reads NO_REGRESSION."""
from __future__ import annotations

TITLE = "H3VK-MAX: MiniMax-H3 largest preset on gfx1151 Windows, mirror Vulkan (head) vs upstream ROCm (base)"
MODE = "regression"
NEEDS = ["windows", "gpu", "rocm", "exclusive_gpu"]
OOM_MARKERS = ("device lost", "ErrorDeviceLost", "DEVICE_LOST", "out of memory", "OutOfDeviceMemory",
               "OutOfHostMemory", "failed to allocate")


def _vid(o: dict) -> dict:
    return (o or {}).get("h3vid") or {}


def _rec(o: dict) -> dict:
    return _vid(o).get("record") or {}


def _outcome(o: dict) -> str:
    r = _rec(o)
    if r.get("verdict") == "ok" and (r.get("render") or {}).get("mp4_sha256"):
        return "rendered"
    if r.get("verdict") in ("refused", "error") and r.get("error"):
        return r["verdict"]
    return "none" if _vid(o).get("rc") != "timeout" else "timeout"


def _oom_lines(o: dict) -> list:
    return [ln for ln in (_vid(o).get("log_hits") or []) if any(m.lower() in ln.lower() for m in OOM_MARKERS)]


def gates(obs: dict) -> list:
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        args = o.get("args") or {}
        out.append((f"{name}: ran on Windows", (o.get("env") or {}).get("platform") == "win32", (o.get("env") or {}).get("platform")))
        out.append((f"{name}: largest preset requested", (args.get("width"), args.get("height"), args.get("frames"),
                    args.get("vid_steps")) == (1024, 1024, 345, 1), str(args)))
        sm = ((o.get("smoke") or {}).get("record") or {})
        out.append((f"{name}: Studio imports from its own tree", sm.get("verdict") == "ok" and sm.get("tree_ok") is True,
                    f"{sm.get('verdict')} {sm.get('tree_ok')}"))
        r = _rec(o)
        out.append((f"{name}: h3vid arm imported its own tree", r.get("tree_ok") is True, str(r.get("tree_ok"))))
        out.append((f"{name}: h3vid finished with an outcome", _outcome(o) != "none", _outcome(o)))
    inst_b = (_vid(obs.get("base")).get("install_record") or {}).get("accelerator")
    inst_h = (_vid(obs.get("head")).get("install_record") or {}).get("accelerator")
    out.append(("arms engaged ROCm (base) and Vulkan (head)", (inst_b, inst_h) == ("rocm", "vulkan"), f"{inst_b} / {inst_h}"))
    return out


def head_is_worse(base: dict, head: dict) -> tuple:
    b, h = _outcome(base), _outcome(head)
    if b == "rendered" and h != "rendered":
        return True, f"base rendered, head {h}: {str(_rec(head).get('error'))[:400]} oom {_oom_lines(head)[:3]}"
    if b != "rendered" and h != "rendered":
        return False, f"both failed (pre-existing): base {b}, head {h}"
    return False, f"base {b}, head {h}"


def table(obs: dict) -> str:
    L = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        v, r = _vid(o), _rec(o)
        L.append(f"**{name}** args {o.get('args')} rc {v.get('rc')} wall {v.get('wall_s')} s outcome {_outcome(o)}")
        L.append(f"  install record {v.get('install_record')}")
        L.append(f"  load {r.get('load_s')} s render {r.get('render_wall_s')} s mem {r.get('mem')}")
        st = r.get("status") or {}
        L.append("  status " + str({k: st.get(k) for k in ("engine", "device", "gguf_variant", "offload_policy", "memory_mode")}))
        if r.get("route"):
            L.append(f"  route {r.get('route')}")
        if r.get("render"):
            L.append(f"  render {r.get('render')}")
        if r.get("error"):
            L.append(f"  ERROR {str(r.get('error'))[:1500]}")
        if r.get("traceback"):
            L.append(f"  traceback tail {str(r.get('traceback'))[-1000:]}")
        L.append(f"  oom/device-lost lines {_oom_lines(o)[:10]}")
        for ln in (v.get("log_hits") or [])[-30:]:
            L.append(f"  log: {ln[:300]}")
    return "\n".join(f"- {x}" if x and not x.startswith(("-", " ")) else x for x in L)
