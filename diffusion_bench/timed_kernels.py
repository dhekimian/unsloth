# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Which kernels served the TIMED renders of a Studio run, read from its server log (or its status).

A lever fingerprint taken at load time cannot see a kernel decision that is deferred past the load. Studio's
deferred int8 CUTLASS race (#19308) logs "CUTLASS race ... runs after the first image" at load and runs only after
an idle spell; a client that sends its next request as soon as the last image returns (the external tester's
bench.py) never leaves one, so every timed render ran the slower Triton GEMM while the load-time fingerprint looked
the same. This module splits the server log at the generate requests and reports the state at the timed renders:

  evidence(text, n_pre, n_timed)   -> {"requests", "gemm", "race_in_timed", "attention", "exact_start", ...}
  problems(ev)                     -> [str]: what is wrong with one run on its own (race starved, log incomplete)
  compare(base_ev, head_ev)        -> [str]: levers base served at the timed renders that head did not

Request boundaries (Studio's request log): an image render ends at its "request_completed" POST
/api/inference/images/generate (or /edit); a clip starts at its POST /api/inference/video/generate (async) and ends
at the "completed" video_generation_progress event. n_pre = the renders before the timed ones (cold + warm-ups).

The int8 GEMM at the first timed request:
  "cutlass"        a load-time race result ("run the prebuilt CUTLASS GEMM") or "deferred CUTLASS race done" with
                   at least one winning shape, and no race still pending;
  "triton_raced"   the race ran and the Triton kernel won every shape (a decision, not a starved race);
  "pending"        "runs after the first image" with no race result yet: the timed renders start on Triton;
  "none"           no int8 GEMM race in the log (no CUTLASS on this card, or no int8 GEMM).
``race_in_timed`` = the 1-based timed render during which a pending race finished (that render paid the race).

INT8 attention at the timed renders: the last engagement line before the last timed render ends ("unsloth_int8
(cuda) on N attention modules", "INT8 attention engaged (...): N attention modules", "INT8 attention not engaged"),
and for the MiniMax-H3 video path the exact start ("the first N denoise steps on 16-bit attention"), so
``attention.int8_steps`` = denoise steps per render on INT8 attention.

Studio's ``/api/inference/images/status`` may expose ``deferred_race_status`` ({"state": none / pending / running /
done / cancelled, ...}); when a run recorded it at the first and last timed request, it decides the GEMM state
instead of the log (``source: "status"``).
"""

from __future__ import annotations

import json
import re
from typing import Optional

GEMM_PENDING = re.compile(r"CUTLASS race of (\d+) weight shape\(s\) on (\S+) runs after the first image")
GEMM_PREBUILT = re.compile(r"(\d+) int8 Linear\(s\) on (\S+) run the prebuilt CUTLASS GEMM \((\d+) weight shape")
GEMM_DONE = re.compile(r"deferred CUTLASS race done on (\S+?):? in ([\d.]+) ?s: (\d+) of (\d+) weight shape")
GEMM_DRAIN = re.compile(r"(\d+) render\(s\) ran back to back on the Triton int8 GEMM with the CUTLASS race pending")
ATTN_IMAGE = re.compile(r"int8_attention: unsloth_int8(?: \((\w+)\))? on (\d+) attention modules"
                        r"|INT8 attention \((\w+)\) on (\d+) DiT blocks")
ATTN_VIDEO_ON = re.compile(r"INT8 attention engaged \(([^)]*)\): (\d+) attention modules")
ATTN_OFF = re.compile(r"INT8 attention not engaged \(([^)]*)\)")
EXACT_START = re.compile(r"INT8 attention exact start: the first (\d+) denoise steps on 16-bit attention")
MARK_START, MARK_END = "dbench.render_start", "dbench.render_end"
IMAGE_POST = re.compile(r"^/api/inference/images/(generate|edit)\b")
VIDEO_POST = re.compile(r"^/api/inference/video/generate\b")

GEMM_RANK = {"cutlass": 2, "triton_raced": 2, "race_in_timed": 1, "pending": 0}


def _events(text: str) -> list:
    """[(event text, dict or None)] per log line; non-JSON lines keep their raw text."""
    out = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        d = None
        if s.startswith("{"):
            try:
                d = json.loads(s)
            except ValueError:
                d = None
        out.append(((d.get("event") if isinstance(d, dict) else None) or s, d if isinstance(d, dict) else None))
    return out


def _boundaries(evs: list) -> dict:
    """{"kind", "starts", "ends"}: event indices where each render starts / ends (see the module docstring). A log a
    bench process wrote itself (in-process Studio) carries explicit dbench.render_start / dbench.render_end markers."""
    mk_s = [i for i, (ev, _) in enumerate(evs) if ev == MARK_START]
    mk_e = [i for i, (ev, _) in enumerate(evs) if ev == MARK_END]
    if mk_s and mk_e:
        return {"kind": "marked", "starts": mk_s, "ends": [next((e for e in mk_e if e > s), None) for s in mk_s]}
    img_end, vid_start, vid_end, progress, drain = [], [], [], [], []
    for i, (ev, d) in enumerate(evs):
        if GEMM_DRAIN.search(ev):
            drain.append(i)
        if d is None:
            continue
        if ev == "request_completed" and d.get("method") == "POST" and int(d.get("status_code") or 0) == 200:
            path = str(d.get("path") or "")
            if IMAGE_POST.match(path):
                img_end.append(i)
            elif VIDEO_POST.match(path):
                vid_start.append(i)
        elif ev == "video_generation_progress" and d.get("phase") == "completed":
            vid_end.append(i)
        elif ev == "image_generation_progress":
            progress.append(i)
    if vid_start and not img_end:
        return {"kind": "video", "starts": vid_start, "ends": [next((e for e in vid_end if e > s), None) for s in vid_start]}
    # an image request is logged when it ENDS: the next render starts at its first progress event (or at a line that
    # says this render ran the deferred race first), so a race finished in the idle gap counts as before it
    starts = []
    for k, e in enumerate(img_end):
        prev = img_end[k - 1] if k else -1
        cand = [i for i in progress + drain if prev < i < e]
        starts.append(min(cand) if cand else prev + 1)
    return {"kind": "image", "starts": starts, "ends": img_end}


def evidence(text: str, n_pre: int, n_timed: int, steps: Optional[int] = None,
             race_status: Optional[dict] = None) -> dict:
    """The kernels at the timed renders of one run (module docstring). ``steps``: denoise steps per render (else
    the log's total_steps); ``race_status``: {"before_timed": status, "after_timed": status} from Studio, if any."""
    evs = _events(text or "")
    b = _boundaries(evs)
    out: dict = {"kind": b["kind"], "requests": len(b["ends"]), "n_pre": n_pre, "n_timed": n_timed, "source": "log"}
    need = n_pre + n_timed
    if len(b["ends"]) < need or any(e is None for e in b["ends"][:need]):
        out["incomplete"] = f"{len(b['ends'])} render(s) in the log, {need} expected"
        return out
    t_start = b["starts"][n_pre]
    timed_starts = b["starts"][n_pre:need]
    timed_ends = b["ends"][n_pre:need]
    t_end = timed_ends[-1]
    pending: dict = {}
    won = 0
    resolved = False
    gemm_at_start = None
    race_in_timed = None
    drained = []
    attn = None
    exact = None
    total_steps = None
    for i, (ev, d) in enumerate(evs):
        if i > t_end:
            break
        if gemm_at_start is None and i >= t_start:
            gemm_at_start = _gemm_state(pending, resolved, won)
        if d is not None and d.get("total_steps") and str(d.get("phase")) == "denoise" and i >= t_start:
            total_steps = max(total_steps or 0, int(d["total_steps"]))
        m = GEMM_PENDING.search(ev)
        if m:
            pending[m.group(2)] = pending.get(m.group(2), 0) + int(m.group(1))
            continue
        m = GEMM_PREBUILT.search(ev)
        if m:
            resolved, won = True, won + int(m.group(3))
            continue
        m = GEMM_DONE.search(ev)
        if m:
            pending.pop(m.group(1), None)
            resolved, won = True, won + int(m.group(3))
            if i >= t_start and race_in_timed is None and gemm_at_start == "pending" and not pending:
                race_in_timed = max(k for k, st in enumerate(timed_starts) if st <= i) + 1
            continue
        m = GEMM_DRAIN.search(ev)
        if m:
            drained.append(int(m.group(1)))
            continue
        m = ATTN_IMAGE.search(ev) or ATTN_VIDEO_ON.search(ev)
        if m:
            attn = {"engaged": True, "modules": int(m.group(2) or m.group(4)), "line": ev[:200]}
            continue
        m = ATTN_OFF.search(ev)
        if m:
            attn = {"engaged": False, "modules": 0, "line": ev[:200]}
            continue
        m = EXACT_START.search(ev)
        if m:
            exact = int(m.group(1))
    if gemm_at_start is None:
        gemm_at_start = _gemm_state(pending, resolved, won)
    gemm = gemm_at_start
    if gemm == "pending" and race_in_timed:
        gemm = "race_in_timed"
    out.update({"gemm": gemm, "gemm_at_first_timed": gemm_at_start, "race_in_timed": race_in_timed,
                "gemm_pending_at_end": sum(pending.values()), "cutlass_shapes_won": won, "drain_lines": drained})
    if race_status:
        st0 = str((race_status.get("before_timed") or {}).get("state") or "")
        st1 = str((race_status.get("after_timed") or {}).get("state") or "")
        if st0:
            out["source"] = "status"
            out["race_status"] = {"before_timed": st0, "after_timed": st1}
            if st0 in ("pending", "running"):
                out["gemm"] = "race_in_timed" if st1 == "done" else "pending"
            elif st0 == "done" and out["gemm"] in ("pending", "race_in_timed", "none"):
                out["gemm"] = "cutlass"
    steps = steps or total_steps
    a = dict(attn or {"engaged": None, "modules": None})
    if exact is not None and a.get("engaged"):
        a["exact_start"] = exact
    if a.get("engaged") is not None and steps:
        a["int8_steps"] = max(0, int(steps) - (exact or 0)) if a["engaged"] else 0
        a["steps"] = int(steps)
    out["attention"] = a
    return out


def _gemm_state(pending: dict, resolved: bool, won: int) -> str:
    if any(pending.values()):
        return "pending"
    if resolved:
        return "cutlass" if won else "triton_raced"
    return "none"


def describe(ev: dict) -> str:
    """One short cell for a table: the GEMM and INT8 attention at the timed renders."""
    if not ev:
        return "UNAVAILABLE"
    if ev.get("incomplete"):
        return f"log incomplete ({ev['incomplete']})"
    g = {"cutlass": "CUTLASS", "triton_raced": "Triton (raced)", "pending": "Triton (race pending)",
         "none": "no race"}.get(ev.get("gemm"), str(ev.get("gemm")))
    if ev.get("gemm") == "race_in_timed":
        g = f"race in timed render {ev.get('race_in_timed')}"
    a = ev.get("attention") or {}
    if a.get("engaged") is None:
        at = "attn ?"
    elif not a["engaged"]:
        at = "INT8 attn off"
    else:
        at = f"INT8 attn {a.get('modules')}" + (f", {a['int8_steps']}/{a['steps']} steps" if a.get("steps") else "")
    return f"GEMM {g}; {at}" + (" [status]" if ev.get("source") == "status" else "")


def problems(ev: Optional[dict]) -> list:
    """What is wrong with one run's timed renders on their own (independent of the other arm)."""
    if not ev:
        return ["no timed-render kernel evidence (no server log)"]
    if ev.get("incomplete"):
        return [f"server log incomplete: {ev['incomplete']}"]
    out = []
    if ev.get("gemm") == "pending":
        out.append("STARVED int8 GEMM: the deferred CUTLASS race was still pending through every timed render "
                   "(Triton served them; no race result in the log)")
    elif ev.get("gemm") == "race_in_timed":
        out.append(f"int8 GEMM: the deferred CUTLASS race ran inside timed render {ev.get('race_in_timed')}")
    return out


def compare(base: Optional[dict], head: Optional[dict]) -> list:
    """Levers base served at its timed renders that head did not (each a FAIL)."""
    out = []
    if not base or not head or base.get("incomplete") or head.get("incomplete"):
        return out
    rb, rh = GEMM_RANK.get(base.get("gemm")), GEMM_RANK.get(head.get("gemm"))
    if rb is not None and rh is not None and rh < rb:
        out.append(f"int8 GEMM at the timed renders: base {describe_gemm(base)}, head {describe_gemm(head)}")
    elif base.get("gemm") in GEMM_RANK and head.get("gemm") == "none":
        out.append(f"int8 GEMM at the timed renders: base {describe_gemm(base)}, head has no int8 GEMM race")
    elif base.get("gemm") == "cutlass" and head.get("gemm") == "triton_raced":
        out.append("int8 GEMM at the timed renders: base CUTLASS, head's race kept Triton on every shape")
    ab, ah = base.get("attention") or {}, head.get("attention") or {}
    if ab.get("engaged") and not ah.get("engaged"):
        out.append(f"INT8 attention at the timed renders: base {ab.get('modules')} modules, head "
                   + ("not engaged" if ah.get("engaged") is False else "logged no engagement"))
    elif ab.get("engaged") and ah.get("engaged") and (ah.get("modules") or 0) < (ab.get("modules") or 0):
        out.append(f"INT8 attention modules: base {ab.get('modules')}, head {ah.get('modules')}")
    if ab.get("int8_steps") is not None and ah.get("int8_steps") is not None and ah["int8_steps"] < ab["int8_steps"]:
        out.append(f"INT8 attention steps per render: base {ab['int8_steps']}/{ab.get('steps')}, head "
                   f"{ah['int8_steps']}/{ah.get('steps')} (exact start {ah.get('exact_start') or 0} step(s))")
    return out


def describe_gemm(ev: dict) -> str:
    return describe(ev).split(";")[0].replace("GEMM ", "")


def marked_log(chunks: list) -> str:
    """A log with explicit render markers from [(lines before the render, lines during it)] per render, for a bench
    process that captured Studio's lines itself (in-process Studio: levers.LogTap)."""
    out = []
    for before, during in chunks:
        out += [str(x) for x in before]
        out.append(json.dumps({"event": MARK_START}))
        out += [str(x) for x in during]
        out.append(json.dumps({"event": MARK_END}))
    return "\n".join(out) + "\n"


def gaps(requests: list) -> list:
    """Idle seconds between consecutive requests of one run (t1 of one to t0 of the next), in run order."""
    rs = [r for r in requests or [] if isinstance(r.get("t0"), (int, float)) and isinstance(r.get("t1"), (int, float))]
    return [round(rs[i]["t0"] - rs[i - 1]["t1"], 3) for i in range(1, len(rs))]
