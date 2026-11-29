#!/usr/bin/env python3
"""Criteria for probes/h3vk_probe.py: the stable-diffusion.cpp build Studio's Auto load of unsloth/MiniMax-H3-GGUF
installs on gfx1151 Windows with ROCm torch.

Defect (base): the pinned mirror release ships no Windows ROCm bundle, so the load installs leejet upstream's ROCm
build and prints "lacks the MiniMax-H3 fixes". Fixed (head): the load installs the mirror's (unslothai) pinned
win-vulkan-x64 bundle, prints no such warning, keeps the GPU placement, and renders 864x480x124 to an MP4.
Timings, hashes and the engaged build are tabled for both states (the KILL call on speed is made from the table)."""
from __future__ import annotations

TITLE = "H3VK: MiniMax-H3 sd.cpp build pick on gfx1151 Windows (mirror Vulkan vs upstream ROCm)"
MODE = "differential"
NEEDS = ["windows", "gpu", "rocm", "exclusive_gpu"]
MIRROR = "unslothai/stable-diffusion.cpp"
UPSTREAM = "leejet/stable-diffusion.cpp"
PIN = "master-982-0518b34-u6bc0f39"


def _vid(o: dict) -> dict:
    return (o or {}).get("h3vid") or {}


def _rec(o: dict) -> dict:
    return _vid(o).get("record") or {}


def _inst(o: dict) -> dict:
    """The install record (repo, tag, accelerator) plus the asset the installer's own log says it downloaded."""
    rec = dict(_vid(o).get("install_record") or {})
    for ln in _vid(o).get("install_lines") or []:
        if ln.startswith("downloading sd-"):
            rec["asset"] = ln.split()[1]
    return rec


def _warned(o: dict) -> bool:
    """The installer's own warning line ("warning: <repo> has no <tag>; this build lacks the MiniMax-H3 fixes"),
    not any log line that mentions the phrase (the head's sd_cpp.h3_mirror_vulkan info line names it too)."""
    return any(ln.startswith("warning: ") and "lacks the MiniMax-H3 fixes" in ln
               for ln in _vid(o).get("install_lines") or [])


def _rendered(o: dict) -> bool:
    r = _rec(o)
    res = ((r.get("render") or {}).get("result") or {})
    return (r.get("verdict") == "ok" and bool((r.get("render") or {}).get("mp4_sha256"))
            and res.get("width") == 864 and res.get("height") == 480 and res.get("num_frames") == 124)


def gates(obs: dict) -> list:
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        plat = (o.get("env") or {}).get("platform")
        out.append((f"{name}: ran on Windows", plat == "win32", plat))
        sm = ((o.get("smoke") or {}).get("record") or {})
        out.append((f"{name}: Studio imports from its own tree", sm.get("verdict") == "ok" and sm.get("tree_ok") is True,
                    f"verdict {sm.get('verdict')} tree_ok {sm.get('tree_ok')}"))
        out.append((f"{name}: torch is ROCm on gfx1151", (sm.get("torch") or {}).get("arch") == "gfx1151"
                    and bool((sm.get("torch") or {}).get("hip")), str(sm.get("torch"))))
        r = _rec(o)
        out.append((f"{name}: h3vid arm imported its own tree", r.get("tree_ok") is True, str(r.get("tree_ok"))))
        out.append((f"{name}: h3vid installed a fresh managed build", bool(_inst(o)) and
                    str(o.get("wipe_before_h3vid", "")).startswith(("wiped", "absent")),
                    f"{o.get('wipe_before_h3vid')} record {_inst(o)}"))
    return out


def base_shows_defect(base: dict) -> tuple:
    inst = _inst(base)
    warned = _warned(base)
    shown = (inst.get("repo") == UPSTREAM and inst.get("accelerator") == "rocm"
             and "rocm" in str(inst.get("asset", "")).lower() and warned)
    return shown, f"base installed {inst.get('repo')} {inst.get('tag')} {inst.get('asset')}, warning {warned}"


def head_is_fixed(head: dict) -> tuple:
    inst = _inst(head)
    warned = _warned(head)
    st = _rec(head).get("status") or {}
    ok = (inst.get("repo") == MIRROR and inst.get("tag") == PIN and inst.get("accelerator") == "vulkan"
          and "win-vulkan" in str(inst.get("asset", ""))
          and not warned and st.get("device") == "cuda" and _rendered(head))
    return ok, (f"head installed {inst.get('repo')} {inst.get('tag')} {inst.get('asset')}, warning {warned}, "
                f"device {st.get('device')}, rendered {_rendered(head)}")


def state_is_fixed(name: str, obs: dict) -> tuple:
    return head_is_fixed(obs)


def _row(name: str, o: dict) -> list:
    v = _vid(o)
    r = v.get("record") or {}
    pf = ((o.get("prefetch") or {}).get("record") or {})
    L = [f"**{name}** h3vid rc {v.get('rc')} wall {v.get('wall_s')} s verdict {r.get('verdict')} stage {r.get('stage')}"]
    if pf:
        L.append(f"  prefetch load {pf.get('load_s')} s verdict {pf.get('verdict')} (download billed here)")
    L.append(f"  install record {v.get('install_record')}")
    L.append(f"  installer lacks-H3-fixes warning: {_warned(o)}")
    for ln in v.get("install_lines") or []:
        L.append(f"  installer: {ln[:300]}")
    L.append(f"  load {r.get('load_s')} s, render {r.get('render_wall_s')} s")
    st = r.get("status") or {}
    if st:
        L.append("  status " + str({k: st.get(k) for k in ("engine", "device", "dtype", "gguf_variant", "offload_policy",
                                                            "memory_mode", "attention_backend") if k in st}))
    if r.get("route"):
        L.append(f"  route {r.get('route')}")
    if r.get("render"):
        L.append(f"  render {r.get('render')}")
    if r.get("error"):
        L.append(f"  ERROR {str(r.get('error'))[:1500]}")
    if r.get("traceback"):
        L.append(f"  traceback tail {str(r.get('traceback'))[-800:]}")
    L.append(f"  mem {r.get('mem')}")
    for ln in (v.get("log_hits") or [])[-30:]:
        L.append(f"  log: {ln[:300]}")
    return L


def table(obs: dict) -> str:
    L = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        L.append(f"{name} env {o.get('env')} items {o.get('items')} wipe {o.get('wipe_before_h3vid')}")
        L.extend(_row(name, o))
    return "\n".join(f"- {x}" if x and not x.startswith(("-", " ")) else x for x in L)
