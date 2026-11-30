#!/usr/bin/env python3
"""Criteria for probes/h3pf_probe.py (PR 20345, MiniMax-H3 conditioner page-cache prefetch).

Regression mode, base = #20345's parent, head = the merge commit. On gfx1151 the question is whether the head
changes anything on the real video.py gate (stream mode, prefetch thread, resident copy, encoder output), and,
when the prefetch is forced on the head, whether it is safe (no crash / OOM, identical weights and output on and
off). Probes observe; this judges."""
from __future__ import annotations

TITLE = ("gfx1151 (PR 20345 merged, base = parent): H3 conditioner prefetch engagement on the stream_h3_text_encoder "
         "gate, plus forced prefetch on vs off (ABBA, cold file pages)")
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia", "discrete_gpu"]


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_") and isinstance(v, dict)}


def _ok(r):
    return r.get("rc") == 0 and not r.get("timed_out") and not r.get("error")


def gates(obs):
    out = []
    for name, o in _states(obs).items():
        n = o.get("natural") or {}
        sep_ok = any(f"{s}{name}{s}" in str(n.get("te_module_file")) for s in ("/", "\\"))
        out.append((f"{name}: weights built", bool(o.get("weights")), str(o.get("error") or "")))
        out.append((f"{name}: natural run completed", _ok(n),
                    f"rc={n.get('rc')} timeout={n.get('timed_out')} {str(n.get('error'))[:200]}"))
        out.append((f"{name}: torch is a ROCm build", bool(n.get("hip")), str(n.get("hip"))))
        out.append((f"{name}: gfx1151 visible", "gfx1151" in str(n.get("arch")), str(n.get("arch"))))
        out.append((f"{name}: checkout's own module", sep_ok, str(n.get("te_module_file"))))
        out.append((f"{name}: the stream call returned a mode", n.get("stream_mode") is not None,
                    str(n.get("stream_mode"))))
        out.append((f"{name}: prefetch code present = (state is head)", bool(n.get("has_prefetch")) == (name == "head"),
                    str(n.get("has_prefetch"))))
        if name == "head":
            f = o.get("forced") or []
            out.append(("head: 4 forced ABBA arms ran", len(f) == 4 and all(_ok(r) for r in f),
                        "; ".join(f"{r.get('tag')} rc={r.get('rc')} {str(r.get('error'))[:120]}" for r in f)))
    return out


def table(obs):
    lines = ["| state | integrated | host pinning | stream mode | prefetch started | thread | resident MiB | out sha256 (12) |",
             "|---|---|---|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        n = o.get("natural") or {}
        lines.append(f"| {name} | {n.get('integrated_status')} | {n.get('host_pinning_allowed')} | {n.get('stream_mode')} | "
                     f"{n.get('started')} | {n.get('threads_after_start')} | {n.get('resident_copied_mib')} | "
                     f"{str(n.get('out_sha256'))[:12]} |")
    h = _states(obs).get("head") or {}
    if h.get("forced"):
        lines += ["", "Forced on head (start_h3_te_prefetch called directly, idle window "
                  f"{h.get('idle_s')} s, then keep_h3_te_resident):", "",
                  "| arm | evict | started | read MiB | prefetch s | keep s | ready s | copied MiB | MemAvail min MiB | dev free min MiB | GTT max MiB | VmHWM MiB | params == file | out sha256 (12) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in h["forced"]:
            st = r.get("status_end") or {}
            ps = r.get("param_sha256") == r.get("weights_param_sha256")
            lines.append(
                f"| {r.get('tag')} | {r.get('evict')} | {r.get('started')} | {r.get('prefetch_read_mib')} | "
                f"{_f(r.get('prefetch_seconds'))} | {_f(r.get('keep_s'))} | {_f(r.get('ready_s'))} | "
                f"{r.get('resident_copied_mib')} | {r.get('mem_avail_min_mib')} | {r.get('dev_free_min_mib')} | "
                f"{r.get('gtt_used_max_mib')} | {st.get('VmHWM')} | {ps} | {str(r.get('out_sha256'))[:12]} |")
    for name, o in _states(obs).items():
        lines += ["", f"{name} natural Studio log lines:"] + [f"    {x}" for x in (o.get("natural") or {}).get("log") or []]
    if h.get("forced"):
        lines += ["", "head forced arm 0 log lines:"] + [f"    {x}" for x in h["forced"][0].get("log") or []]
    return "\n".join(lines)


def _f(v):
    return "" if v is None else f"{v:.2f}"


def head_is_worse(base, head):
    bn, hn = base.get("natural") or {}, head.get("natural") or {}
    bad = []
    if hn.get("stream_mode") != bn.get("stream_mode"):
        bad.append(f"stream mode moved {bn.get('stream_mode')} -> {hn.get('stream_mode')}")
    if hn.get("out_sha256") != bn.get("out_sha256"):
        bad.append("encoder output differs between base and head")
    if hn.get("stream_mode") != "stream_lazy" and (hn.get("threads_after_start") or hn.get("started")):
        bad.append("a prefetch thread exists off the stream_lazy gate")
    if hn.get("resident_copied_mib") != bn.get("resident_copied_mib"):
        bad.append(f"resident copy moved {bn.get('resident_copied_mib')} -> {hn.get('resident_copied_mib')}")
    f = head.get("forced") or []
    for r in f:
        if not _ok(r):
            bad.append(f"forced {r.get('tag')} failed rc={r.get('rc')} {str(r.get('error'))[:120]}")
        elif r.get("param_sha256") != r.get("weights_param_sha256"):
            bad.append(f"forced {r.get('tag')}: weights after the copy differ from the file")
    outs = {r.get("out_sha256") for r in f if _ok(r)}
    if len(outs) > 1:
        bad.append("forced on / off outputs differ")
    if bad:
        return True, "; ".join(bad)
    eng = [r for r in f if r.get("started")]
    return False, (f"natural gate: mode {hn.get('stream_mode')} on both states, prefetch started = {hn.get('started')}, "
                   f"output identical; forced: {len(eng)} of {len(f)} arms started a prefetch, every arm's weights "
                   "and output identical")
