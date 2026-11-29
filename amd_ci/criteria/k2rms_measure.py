#!/usr/bin/env python3
"""Criteria for probes/k2rms_probe.py --items wsmoke,rms (r14b item 3, r14-neon0#3): Windows gfx1151 Krea-2-Turbo
1024^2, 8 steps, speed_mode=eager on main. Gates prove the arm rendered on gfx1151 / Windows at the eager tier and that
the profiled denoiser call attributed Krea2RMSNorm ranges. The table carries both share estimates and the
pre-registered gate: a fused RMSNorm kernel is worth writing only if the share is >= 5% of the denoise."""
from __future__ import annotations

TITLE = "gfx1151 Windows r14b: Krea-2-Turbo eager Krea2RMSNorm share of one denoiser call (r14-neon0#3)"
MODE = "regression"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "windows"]
GATE = 0.05


def _r(h):
    return h.get("rms") or {}


def _sps(r):
    return [x.get("s_per_step") for x in (r.get("renders") or []) if isinstance(x.get("s_per_step"), (int, float))]


def gates(obs: dict) -> list:
    h = obs.get("head") or {}
    env = h.get("env") or {}
    arch = str(env.get("arch") or "")
    out = [("gfx1151", arch.startswith("gfx1151"), arch), ("windows", env.get("platform") == "win32", env.get("platform"))]
    for it in [x for x in ((h.get("args") or {}).get("items") or "").split(",") if x]:
        if h.get(f"{it}_error"):
            out.append((f"{it} no exception", False, str(h[f"{it}_error"])[-300:]))
    r = _r(h)
    out.append(("rendered 2 timed", r.get("verdict") == "ok" and len(_sps(r)) >= 2,
                f"verdict {r.get('verdict')} {str(r.get('error'))[:200]}"))
    sm = (r.get("status") or {}).get("speed_mode")
    out.append(("speed eager", sm == "eager", f"speed_mode {sm}"))
    p = r.get("rms_prof") or {}
    tr = p.get("trace") or {}
    out.append(("Krea2RMSNorm modules found", (p.get("n_modules") or 0) > 0, f"{p.get('n_modules')} {p.get('roles')}"))
    out.append(("profiled call reached", p.get("wall_ms") is not None, f"wall_ms {p.get('wall_ms')} {p.get('error')}"))
    out.append(("ranges attributed to kernels", (tr.get("rms_device_ms") or 0) > 0,
                f"ranges {tr.get('n_ranges')} launches {tr.get('n_launch_events')} rms_device_ms "
                f"{tr.get('rms_device_ms')} {str(p.get('trace_error'))[:200]}"))
    out.append(("replay ran", ((p.get("replay") or {}).get("ms_per_call_total") or 0) > 0,
                f"{(p.get('replay') or {}).get('ms_per_call_total')} {str(p.get('replay_error'))[:200]}"))
    return out


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only (head state = main; numbers and the 5% gate in the table)"


def table(obs: dict) -> str:
    h = obs.get("head") or {}
    r = _r(h)
    p = r.get("rms_prof") or {}
    tr = p.get("trace") or {}
    rp = p.get("replay") or {}
    sps = _sps(r)
    L = [f"env {h.get('env')}", f"smoke {h.get('wsmoke')}", f"prefetch {h.get('krea_prefetch')}",
         f"item seconds {h.get('item_s')}", f"status speed_mode {(r.get('status') or {}).get('speed_mode')} "
         f"optims {(r.get('status') or {}).get('speed_optims')} transformer_quant "
         f"{(r.get('status') or {}).get('transformer_quant')}", f"timed s/step {sps}", f"load s {r.get('load_s')}",
         f"profiled denoiser call {p.get('step')} of {p.get('calls')}: wall {p.get('wall_ms')} ms (under the profiler)",
         f"Krea2RMSNorm modules {p.get('n_modules')} roles {p.get('roles')}", ""]
    L.append("| estimate | RMSNorm ms / call | denominator ms | share |")
    L.append("|---|---|---|---|")
    L.append(f"| profiler, device kernels joined by correlation id | {tr.get('rms_device_ms')} | all device "
             f"{tr.get('device_ms')} | {tr.get('rms_share_of_device')} |")
    L.append(f"| profiler, same vs profiled wall | {tr.get('rms_device_ms')} | wall {p.get('wall_ms')} | "
             f"{tr.get('rms_share_of_wall')} |")
    if sps:
        s = sorted(sps)[len(sps) // 2] * 1e3
        L.append(f"| profiler kernels vs unprofiled s/step | {tr.get('rms_device_ms')} | {round(s, 1)} | "
                 f"{round((tr.get('rms_device_ms') or 0) / s, 5)} |")
        L.append(f"| isolated replay x call count vs unprofiled s/step | {rp.get('ms_per_call_total')} | {round(s, 1)} | "
                 f"{round((rp.get('ms_per_call_total') or 0) / s, 5)} |")
    L.append(f"| isolated replay vs profiled wall | {rp.get('ms_per_call_total')} | wall {p.get('wall_ms')} | "
             f"{rp.get('share_of_wall')} |")
    L.append("")
    L.append(f"by role device ms {tr.get('by_role_device_ms')}; cpu ms {tr.get('by_role_cpu_ms')}; "
             f"gpu_user_annotation ms {tr.get('gpu_user_annotation_ms')}")
    L.append(f"RMSNorm kernels {tr.get('rms_kernels_ms')}")
    L.append("")
    L.append("| role | shape | dtype | calls | ms/call | ms total | weight dtype |")
    L.append("|---|---|---|---|---|---|---|")
    for x in rp.get("rows") or []:
        L.append(f"| {x.get('role')} | {x.get('shape')} | {x.get('dtype')} | {x.get('calls')} | {x.get('ms_per_call')} | "
                 f"{x.get('ms_total')} | {x.get('weight_dtype')} |")
    L.append("")
    shares = [v for v in (tr.get("rms_share_of_device"), tr.get("rms_share_of_wall")) if isinstance(v, (int, float))]
    if shares:
        hi = max(shares)
        L.append(f"VERDICT fused Krea2RMSNorm kernel: {'GO' if hi >= GATE else 'NO-GO'} (max profiler share "
                 f"{round(hi, 4)}; gate {GATE})")
    else:
        L.append("VERDICT fused Krea2RMSNorm kernel: INCONCLUSIVE (no profiler share)")
    L.append("")
    L.append("top device ops of the profiled call:")
    for x in (p.get("top_ops") or [])[:25]:
        L.append(f"  {x.get('ms')} ms x{x.get('count')} {x.get('name')}")
    return "\n".join(f"- {x}" if x and not x.startswith(("-", "|", " ")) else x for x in L)
