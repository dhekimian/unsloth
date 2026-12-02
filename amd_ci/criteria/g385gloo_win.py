#!/usr/bin/env python3
"""Criteria: unsloth native FSDP2 over gloo with GPU tensors on Windows ROCm torch (G385).

Differential. The base shows the defect when the unsloth_gpu cell (shard_model, 2 ranks over gloo, GPU
visible) does not finish cleanly on both ranks without a refusal: a rank crashed (e.g. 3221225477 =
0xC0000005), timed out, or raised. The head is fixed when that cell refuses with a clean exit on both ranks
(no native crash), the ACCELERATE_USE_CPU=1 workaround cell finishes cleanly, and the new unit test file passes.
Raw torch cells (gloo collectives and torch fully_shard on cuda vs cpu) are reported in the notes: they say
whether the crash is torch's gloo itself.
Gates: both states ran on Windows ROCm torch with the GPU visible, imported their own checkout, and the
CPU control cells (raw allreduce on cpu, fsdp on cpu) finished cleanly.
"""

from __future__ import annotations

TITLE = "Windows ROCm: unsloth native FSDP2 over gloo with GPU tensors"
MODE = "differential"
NEEDS = ["rocm", "gpu", "windows", "multi_gpu"]


def _cell(o, k):
    return ((o or {}).get("cells") or {}).get(k) or {}


def _norm(p):
    import os
    return os.path.normcase(os.path.normpath(str(p)))


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        r0 = (_cell(o, "raw_allreduce_cpu").get("ranks") or [{}])[0]
        out.append((f"{name} ran on Windows ROCm torch with the GPU visible",
                    r0.get("platform") == "win32" and bool(r0.get("hip")) and r0.get("cuda_available") is True,
                    f"platform {r0.get('platform')} torch {r0.get('torch')} hip {r0.get('hip')} "
                    f"gpu {r0.get('cuda_available')} {r0.get('device_name')} nccl {r0.get('nccl_available')} "
                    f"runner {o.get('runner_name')}"))
        files = [r.get("native_file") for r in (_cell(o, "unsloth_gpu").get("ranks") or []) if r.get("native_file")]
        ck = _norm(o.get("checkout") or "<none>")
        out.append((f"{name} unsloth cell loaded the state's fsdp2_native.py",
                    bool(files) and all(_norm(f).startswith(ck) for f in files), ", ".join(files) or "not loaded"))
        for k in ("raw_allreduce_cpu", "fsdp_cpu"):
            c = _cell(o, k)
            out.append((f"{name} CPU control {k} finished", c.get("all_clean") is True,
                        f"rcs {c.get('rcs')} last {c.get('last_stages')}"))
    return out


def _row(name, k, c):
    ranks = c.get("ranks") or []
    err = "; ".join(str(r.get("error") or "")[:120] for r in ranks if r.get("error"))
    av = any(r.get("access_violation_in_log") for r in ranks)
    return (f"| {name} | {k} | {c.get('rcs')} {c.get('rcs_hex')} | {c.get('last_stages')} | "
            f"{'yes' if av else 'no'} | {'refused' if c.get('refused') else ''} {err} |")


def table(obs):
    rows = ["| state | cell | exit codes | last stage per rank | 0xC0000005 in log | error / refusal |",
            "|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name) or {}
        for k, c in (o.get("cells") or {}).items():
            rows.append(_row(name, k, c))
    notes = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        for k in ("unsloth_gpu",):
            for r in _cell(o, k).get("ranks") or []:
                if r.get("gloo_frames"):
                    notes.append(f"{name} {k} rank {r.get('rank')} gloo frames: {r['gloo_frames'][:2]}")
                if r.get("refusal"):
                    notes.append(f"{name} {k} rank {r.get('rank')} refusal: {r['refusal'][:400]}")
        notes.append(f"{name} pytest: {(o.get('pytest') or {}).get('rc')} "
                     f"{str((o.get('pytest') or {}).get('tail') or '')[-200:]!r}")
    return "\n".join(rows) + "\n\n" + "\n".join(f"- {n}" for n in notes)


def base_shows_defect(base):
    c = _cell(base, "unsloth_gpu")
    if not c:
        return False, "no unsloth_gpu cell"
    bad = not c.get("all_clean") and not c.get("refused")
    return bad, f"unsloth_gpu rcs {c.get('rcs')} {c.get('rcs_hex')} last {c.get('last_stages')} crashed {c.get('crashed')}"


def head_is_fixed(head):
    c = _cell(head, "unsloth_gpu")
    w = _cell(head, "unsloth_cpuenv")
    pt = (head or {}).get("pytest") or {}
    ok_refuse = c.get("refused") is True and c.get("rcs") == [0, 0] and not c.get("crashed")
    ok_cpu = w.get("all_clean") is True
    ok_pt = pt.get("rc") == 0
    return (ok_refuse and ok_cpu and ok_pt,
            f"unsloth_gpu refused {c.get('refused')} rcs {c.get('rcs')}; ACCELERATE_USE_CPU=1 clean {ok_cpu} "
            f"rcs {w.get('rcs')}; unit tests rc {pt.get('rc')}")
