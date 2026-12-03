# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Lever fingerprint per Studio cell: the runtime half of Studio's per-GPU lever guard.

Studio's CPU guard (``studio/backend/tests/test_diffusion_gpu_lever_matrix.py`` with its reviewed golden
``tests/fixtures/diffusion_gpu_lever_golden.json``) resolves every per-GPU speed lever per hardware profile x family
with torch mocked to that card, and fails a PR that loses one. It cannot see a race outcome, a clock or the kernel a
real load ends on. This module records what a real load DID engage, under the guard's profile ids and lever names
where they overlap, so a cell maps to a golden cell (same card class -> same profile id) and two rounds of the same
cell can be diffed:

  fingerprint(status, lines, gpu, target)   -> {profile, family, offload, levers{name: {on, cfg, modules, ...}}}
  LogTap                                     Studio's own engagement log lines, captured in process (structlog / logging)
  profile_for(gpu, target, golden)           GPU name -> guard profile id (t4, l4, a100_40, rtx6000_ada, ...)
  golden_expect(golden, fp)                  the golden's prediction for this profile x family, as runtime levers
  diff(before, after)                        [(kind, lever, before, after)]: REGRESSION (lost / fewer modules),
                                             GAIN, CHANGE
  golden_diff(golden, fp)                    [(kind, golden cell, expected, got)]: GOLDEN_MISS (exact levers) / INFO

Sources, per lever, in order: Studio's status (``resolved`` decision records, ``speed_optims``,
``attention_backend``), then the captured log lines (the INT8 attention module count of the H3 video path and the
INT8 GEMM kernel census: CUTLASS / fused-dequant Triton / kept on cuBLAS). A lever with no source is absent, never
"off": a missing source is not a lost lever.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import Any, Optional

SCHEMA = 1

# --------------------------------------------------------------------------------------------- profiles
# Exact torch device names of the guard's real profiles (tests/gpu_profiles.py REAL_PROFILES), plus the rented cards
# whose name differs from the profile they stand for (Colab G4 is the Server edition of the RTX PRO 6000 Blackwell).
NAME_TO_PROFILE = {
    "Tesla T4": "t4",
    "NVIDIA A100-SXM4-40GB": "a100_40",
    "NVIDIA A100-SXM4-80GB": "a100_80",
    "NVIDIA GeForce RTX 3090": "rtx3090",
    "NVIDIA A10G": "a10g",
    "NVIDIA L4": "l4",
    "NVIDIA RTX 6000 Ada Generation": "rtx6000_ada",
    "NVIDIA H100 80GB HBM3": "h100",
    "NVIDIA B200": "b200",
    "NVIDIA GeForce RTX 5090": "rtx5090",
    "NVIDIA RTX PRO 6000 Blackwell Workstation Edition": "rtx_pro6000",
    "NVIDIA RTX PRO 6000 Blackwell Server Edition": "rtx_pro6000",
    "AMD Radeon 8060S Graphics": "gfx1151",
}
# substring -> profile, for names a driver spells differently (PCIe / NVL variants, labels a tester gives a card)
NAME_HINTS = (("A100", "40GB", "a100_40"), ("A100", "80GB", "a100_80"), ("RTX PRO 6000", "", "rtx_pro6000"),
              ("6000 Ada", "", "rtx6000_ada"), ("RTX 3090", "", "rtx3090"), ("H100", "", "h100"), ("B200", "", "b200"),
              ("RTX 5090", "", "rtx5090"), ("L4", "", "l4"), ("T4", "", "t4"), ("8060S", "", "gfx1151"),
              ("Ada", "", "rtx6000_ada"), ("3090", "", "rtx3090"), ("Apple", "", "mps"))
TARGET_TO_PROFILE = {"colab:T4": "t4", "colab:T4-HM": "t4", "kaggle:T4x2": "t4", "colab:L4": "l4",
                     "colab:A100-40": "a100_40", "colab:A100-80": "a100_80", "colab:G4": "rtx_pro6000",
                     "local:B200": "b200", "amd:gfx1151-linux": "gfx1151", "amd:gfx1151-windows": "gfx1151",
                     "mac:macos-15": "mps"}


def golden_profiles(golden: Optional[dict]) -> dict:
    """{device name: profile id} from a golden's ``profiles`` block ("NAME | arch | segment | ...")."""
    out = {}
    profiles = (golden or {}).get("profiles")
    for pid, desc in (profiles.items() if isinstance(profiles, dict) else []):
        # a string "NAME | arch | ..." (schema 1), or a dict naming the device ({"name": ...}); anything else and
        # synthetic profiles are skipped (a golden format this reader does not know never breaks a report)
        name = desc.get("name") if isinstance(desc, dict) else desc if isinstance(desc, str) else None
        synthetic = (desc.get("synthetic") if isinstance(desc, dict) else "synthetic" in str(desc))
        if isinstance(name, str) and name and not synthetic:
            out.setdefault(name.split(" | ", 1)[0].strip(), pid)
    return out


def golden_cells(golden: Optional[dict]) -> dict:
    """The golden's cells as {cell id: raw value}: a dict (schema 1), or a list of {"id": ..., ...} entries."""
    cells = (golden or {}).get("cells")
    if isinstance(cells, dict):
        return cells
    if isinstance(cells, list):
        return {str(c["id"]): c for c in cells if isinstance(c, dict) and c.get("id") is not None}
    return {}


def parse_golden_cell(raw: Any) -> tuple:
    """(cell, problem): ``cell`` = {"on": bool, "cfg", "engaged": list | None, "why"} for a cell this reader
    understands, else (None, why not). Extra keys are allowed (the guard may record more per cell: a selected tile,
    graph-install state); "on" must be a bool (or 0 / 1) and "engaged", when present, a list of names."""
    if not isinstance(raw, dict):
        return None, f"cell is a {type(raw).__name__}, not an object"
    on = raw.get("on")
    if isinstance(on, bool) or on in (0, 1):
        on = bool(on)
    else:
        return None, f"cell has no boolean 'on' ({on!r})"
    eng = raw.get("engaged")
    if eng is not None and not (isinstance(eng, (list, tuple)) and all(isinstance(x, str) for x in eng)):
        return None, f"cell 'engaged' is not a list of names ({type(eng).__name__})"
    # a dual-DiT MoE (Wan 2.2 A14B): the guard records each expert's engaged steps (golden v6+); the union in
    # "engaged" could hide a lever one expert lost, so an item counts as engaged only where every expert has it
    exp = raw.get("experts")
    if exp is not None and not (isinstance(exp, (list, tuple)) and exp and all(
            isinstance(e, (list, tuple)) and all(isinstance(x, str) for x in e) for e in exp)):
        return None, "cell 'experts' is not a list of per-expert name lists"
    return {"on": on, "cfg": raw.get("cfg"), "engaged": list(eng) if eng is not None else None,
            "experts": [list(e) for e in exp] if exp is not None else None, "why": raw.get("why")}, None


def golden_parse_report(golden: Optional[dict]) -> dict:
    """{"cells": n, "parsed": n, "problems": [(id, why)], "profiles": n, "profile_names": n} for a whole golden."""
    cells = golden_cells(golden)
    bad = [(cid, why) for cid, raw in cells.items() for _, why in [parse_golden_cell(raw)] if why]
    return {"cells": len(cells), "parsed": len(cells) - len(bad), "problems": bad,
            "profiles": len((golden or {}).get("profiles") or {}), "profile_names": len(golden_profiles(golden))}


def profile_for(gpu: Any = None, target: Any = None, golden: Optional[dict] = None) -> tuple:
    """(profile id | None, how) for a record's GPU (``rec["gpu"]`` or a name) and target name."""
    name = (gpu.get("label") or gpu.get("name")) if isinstance(gpu, dict) else gpu
    real = gpu.get("name") if isinstance(gpu, dict) else gpu
    table = {**NAME_TO_PROFILE, **golden_profiles(golden)}
    for n in (real, name):
        if n and n in table:
            return table[n], f"gpu name {n!r}"
    for n in (real, name):
        for a, b, pid in NAME_HINTS:
            if n and a in n and b in n:
                return pid, f"gpu name {n!r} contains {a!r}" + (f" + {b!r}" if b else "")
    tname = target.get("name") if isinstance(target, dict) else target
    if tname in TARGET_TO_PROFILE:
        return TARGET_TO_PROFILE[tname], f"target {tname}"
    return None, f"no profile for gpu {real!r} / target {tname!r}"


# ------------------------------------------------------------------------------------------------ log tap
# Studio's engagement lines (video.h3_attn, diffusion.int8_gemm, ...): the only place the H3 video module count and
# the INT8 GEMM kernel census are stated on older trees
TAP_PATTERNS = re.compile(r"h3_attn|int8_gemm|int8_attn|INT8 attention|attention modules|CUTLASS|cuda.graph|"
                          r"CUDA graph|diffusion\.speed|grouped_int8|native_w8a8", re.IGNORECASE)
TAP_MAX = 5000  # a back-to-back preflight run reads every render's lines (timed_kernels)


class LogTap:
    """Captures Studio's engagement log lines in process. Studio logs through structlog, which a bench process never
    configures for stdlib logging, so the tap is a structlog processor put first in the chain (re-installed when
    something reconfigures structlog: ``ensure()``), plus a stdlib handler on the root logger for trees that log
    through ``logging``. Lines are formatted (``%`` args) and filtered by TAP_PATTERNS. Never raises."""

    def __init__(self):
        self.lines: list = []
        self._lock = threading.Lock()
        self._handler: Optional[logging.Handler] = None
        self.sources: set = set()

    def _keep(self, text: str, source: str) -> None:
        if not text or not TAP_PATTERNS.search(text):
            return
        with self._lock:
            if len(self.lines) < TAP_MAX:
                self.lines.append(text[:500])
                self.sources.add(source)

    def _processor(self, logger, method, event_dict):  # structlog processor signature
        try:
            ev = event_dict.get("event")
            args = event_dict.get("positional_args")
            text = str(ev)
            if args and isinstance(ev, str):
                try:
                    text = ev % tuple(args)
                except (TypeError, ValueError):
                    text = f"{ev} {args}"
            self._keep(text, "structlog")
        except Exception:  # noqa: BLE001 - a tap never breaks a log call
            pass
        return event_dict

    def ensure(self) -> "LogTap":
        try:
            import structlog  # noqa: PLC0415

            procs = list(structlog.get_config().get("processors") or [])
            if not any(getattr(p, "__self__", None) is self for p in procs):
                structlog.configure(processors = [self._processor] + procs)
        except Exception:  # noqa: BLE001 - no structlog in this process: the stdlib handler is the tap
            pass
        if self._handler is None:
            tap = self

            class _H(logging.Handler):
                def emit(self, record):
                    try:
                        tap._keep(record.getMessage(), "logging")
                    except Exception:  # noqa: BLE001
                        pass

            self._handler = _H(level = logging.INFO)
            logging.getLogger().addHandler(self._handler)
        return self

    def snapshot(self) -> list:
        with self._lock:
            return list(self.lines)


# ---------------------------------------------------------------------------------------------- parsing
_H3_LINE = re.compile(r"INT8 attention (engaged|not engaged) \(policy (\S+) from (\S+), ([^)]*)\): (\d+) attention modules")
_CUT_LINE = re.compile(r"(\d+) int8 Linear\(s\) on cuda:\d+ run the prebuilt CUTLASS GEMM")
_FUSED_LINE = re.compile(r"(\d+) int8 Linear\(s\) (run the fused-dequant GEMM[^)]*\)|keep cuBLAS) on sm_(\d+)")
_DEFER_LINE = re.compile(r"CUTLASS race of (\d+) weight shape\(s\) on cuda:\d+ runs after the first image")
OFF = (None, "", "none", "off", "false", "disabled", "0")
# a quant lever whose value names a dense dtype ran no quantised weights (Studio reports a dense DiT as "bf16")
DENSE_VALUES = ("bf16", "bfloat16", "fp16", "float16", "fp32", "float32", "dense", "torch.bfloat16", "torch.float16")
_MODULES_IN = re.compile(r"on (\d+) attention modules")


def _off(v) -> bool:
    return (v is False) or (str(v).strip().lower() in [str(x) for x in OFF if x is not None]) or v is None


def gemm_census(lines: list) -> Optional[dict]:
    """{cutlass, fused, cublas, arch, deferred_shapes} from Studio's diffusion.int8_gemm lines (the last install wins:
    a deferred CUTLASS race re-states the count after the first image); None when no such line was captured."""
    out: dict = {}
    for ln in lines or []:
        m = _CUT_LINE.search(ln)
        if m:
            out["cutlass"] = int(m.group(1))
        m = _FUSED_LINE.search(ln)
        if m:
            out["cublas" if m.group(2).startswith("keep cuBLAS") else "fused"] = int(m.group(1))
            out["arch"] = f"sm{m.group(3)}"
        m = _DEFER_LINE.search(ln)
        if m:
            out["deferred_shapes"] = int(m.group(1))
    return out or None


def h3_attention_line(lines: list) -> Optional[dict]:
    """The last ``video.h3_attn: INT8 attention ...: N attention modules`` line, parsed."""
    got = None
    for ln in lines or []:
        m = _H3_LINE.search(ln)
        if m:
            got = {"engaged": m.group(1) == "engaged", "policy": m.group(2), "source": m.group(3),
                   "route": m.group(4), "modules": int(m.group(5)), "line": ln[:300]}
    return got


def _audit(status: dict) -> dict:
    steps = (((status.get("resolved") or {}).get("speed_mode") or {}).get("steps") or [])
    return {str(x.get("step")): x for x in steps if isinstance(x, dict) and x.get("step")}


def _resolved(status: dict, key: str) -> Optional[dict]:
    e = (status.get("resolved") or {}).get(key)
    return e if isinstance(e, dict) else None


# Speed-layer steps a golden ``<family>.autoopt`` cell lists and a runtime status can show (speed_optims / the audit)
AUTOOPT_OBSERVABLE = ("compiled", "cuda_graph", "tf32", "cudnn_benchmark", "channels_last")


def fingerprint(status: Optional[dict], lines: Optional[list] = None, gpu: Any = None, target: Any = None,
                golden: Optional[dict] = None, cell: Optional[dict] = None) -> Optional[dict]:
    """The levers one Studio load engaged. None without a status (nothing loaded)."""
    st = status if isinstance(status, dict) else {}
    if not st:
        return None
    lines = list(lines or [])
    pid, how = profile_for(gpu, target, golden)
    lev: dict = {}
    optims = st.get("speed_optims")
    optims = [str(x) for x in optims] if isinstance(optims, (list, tuple)) else None
    audit = _audit(st)
    for name in AUTOOPT_OBSERVABLE:
        a = audit.get(name)
        if a is not None:
            lev[name] = {"on": a.get("status") == "engaged", "why": None if a.get("status") == "engaged"
                         else (a.get("reason") or a.get("status")), "src": "status.resolved.speed_mode.steps"}
        elif optims is not None:
            lev[name] = {"on": name in optims, "src": "status.speed_optims"}
    if st.get("speed_mode") is not None:
        lev["speed_mode"] = {"on": True, "cfg": st.get("speed_mode"), "src": "status.speed_mode"}
    # INT8 attention: Studio's resolved record (modules counted off the processors), else the H3 log line, else the
    # attention backend name
    ent = _resolved(st, "int8_attention")
    h3 = h3_attention_line(lines)
    if ent is not None and ("modules" not in ent and "engaged" not in ent) and \
            str(ent.get("value")).lower() in ("on", "off"):
        # the bare decision record ({"value": "on", "reason": "... on N attention modules"}): no annotate pass
        m = _MODULES_IN.search(str(ent.get("reason") or ""))
        ent = {**ent, "engaged": str(ent.get("value")).lower() == "on",
               "modules": int(m.group(1)) if m else (h3 or {}).get("modules")}
    if ent is not None and ("modules" in ent or "engaged" in ent):
        n = ent.get("modules")
        on = bool(ent.get("engaged")) if ent.get("engaged") is not None else bool(n)
        lev["int8_attention"] = {"on": on, "modules": n, "cfg": ent.get("impl"), "mode": ent.get("mode"),
                                 "why": None if on else (ent.get("reason") or ent.get("status")),
                                 "src": "status.resolved.int8_attention"}
        if h3 is not None:
            lev["int8_attention"]["log"] = h3["line"]
    elif h3 is not None:
        lev["int8_attention"] = {"on": h3["engaged"], "modules": h3["modules"], "cfg": h3["route"],
                                 "mode": h3["policy"], "why": None if h3["engaged"] else h3["route"],
                                 "src": "log video.h3_attn", "log": h3["line"]}
    elif st.get("attention_backend") is not None:
        lev["int8_attention"] = {"on": "int8" in str(st["attention_backend"]).lower(), "modules": None,
                                 "src": "status.attention_backend"}
    att = _resolved(st, "attention_backend")
    if att is not None or st.get("attention_backend") is not None:
        val = (att or {}).get("engaged") or (att or {}).get("value") or st.get("attention_backend")
        lev["attention_backend"] = {"on": not _off(val), "cfg": val, "modules": (att or {}).get("modules"),
                                    "routed": (att or {}).get("routed"),
                                    "src": "status.resolved.attention_backend" if att else "status.attention_backend"}
    for key in ("transformer_quant", "text_encoder_quant"):
        ent = _resolved(st, key)
        val = st.get(key)
        if ent is not None and ent.get("value") is not None:
            val = ent.get("value")
        if val is not None or ent is not None:
            dense = _off(val) or str(val).strip().lower() in DENSE_VALUES
            lev[key] = {"on": not dense, "cfg": None if _off(val) else val,
                        "why": (ent or {}).get("reason") if dense else None,
                        "src": f"status.resolved.{key}" if ent else f"status.{key}"}
    cache = st.get("transformer_cache")
    if cache is not None or _resolved(st, "transformer_cache") is not None:
        lev["transformer_cache"] = {"on": not _off(cache), "cfg": cache if isinstance(cache, str) else None,
                                    "src": "status.transformer_cache"}
    census = gemm_census(lines)
    if census is not None:
        n_fast = int(census.get("cutlass") or 0) + int(census.get("fused") or 0)
        lev["int8_gemm"] = {"on": n_fast > 0, "cutlass": census.get("cutlass"), "fused": census.get("fused"),
                            "cublas": census.get("cublas"), "deferred_shapes": census.get("deferred_shapes"),
                            "cfg": census.get("arch"), "src": "log diffusion.int8_gemm"}
        lev["int8_gemm_cutlass"] = {"on": bool(census.get("cutlass")), "modules": census.get("cutlass"),
                                    "src": "log diffusion.int8_gemm"}
    offload = st.get("offload_policy")
    return {"schema": SCHEMA, "profile": pid, "profile_how": how, "family": st.get("family"),
            "offload": not _off(offload) if offload is not None else None, "offload_policy": offload,
            "dtype": st.get("dtype"), "levers": lev, "lines": lines[:80], "line_count": len(lines),
            "pinned": sorted(k for k in ("transformer_quant", "text_encoder_quant", "attention_backend",
                                         "int8_attention")
                             if ((cell or {}).get("options") or {}).get(k) not in (None, "auto", "default"))}


def record_fingerprint(rec: dict, golden: Optional[dict] = None) -> Optional[dict]:
    """The record's stored fingerprint (engagement.fingerprint), else one rebuilt from its status (older records:
    status levers only, no log census). None for a non-Studio record or one with no status."""
    if (rec.get("arm") or {}).get("stack") not in (None, "studio") and rec.get("backend") not in ("studio",
                                                                                                    "studio_http"):
        return None
    fp = (rec.get("engagement") or {}).get("fingerprint")
    st = rec.get("status_after") or rec.get("status") or (rec.get("engagement") or {}).get("status_after")
    stored = fp if isinstance(fp, dict) and fp.get("levers") is not None else None
    # re-read with THIS parser from the record's status and stored log lines (a record written by an older
    # toolkit keeps its facts, not its reading of them); a lever only the stored reading has (log lines past the
    # stored 80) is kept from it
    fresh = fingerprint(st, (stored or {}).get("lines") or [], rec.get("gpu"), rec.get("target"), golden,
                        rec.get("cell")) if st else None
    if fresh is None:
        return stored
    if stored:
        for k, v in (stored.get("levers") or {}).items():
            fresh["levers"].setdefault(k, v)
        fresh["line_count"] = stored.get("line_count", fresh.get("line_count"))
    return fresh


# ------------------------------------------------------------------------------------------------- diffs
COUNTED = ("int8_attention", "int8_gemm_cutlass", "attention_backend")


def _show(e: Optional[dict]) -> str:
    if e is None:
        return "<not recorded>"
    if not e.get("on"):
        why = str(e.get("why") or "")
        why = why if len(why) <= 110 else why[:107] + "..."
        return "not engaged" + (f" ({why})" if why else "") + \
            (f" {e['modules']}" if e.get("modules") is not None else "")
    parts = ["engaged"]
    if e.get("modules") is not None:
        parts.append(f"{e['modules']} modules")
    if e.get("cutlass") is not None or e.get("fused") is not None:
        parts.append(f"CUTLASS {e.get('cutlass') or 0} / Triton {e.get('fused') or 0} / cuBLAS {e.get('cublas') or 0}")
    if e.get("cfg") not in (None, True):
        parts.append(f"[{e['cfg']}]")
    return " ".join(parts)


def diff(before: Optional[dict], after: Optional[dict]) -> list:
    """[(kind, lever, before, after)] between two fingerprints of the same cell. REGRESSION: engaged before, off now,
    or a counted lever (INT8 attention modules, CUTLASS Linears) on fewer modules; GAIN: the reverse; CHANGE: still
    engaged, another config. A lever one side never recorded is skipped (no source is not a loss)."""
    out = []
    lb, la = (before or {}).get("levers") or {}, (after or {}).get("levers") or {}
    for name in sorted(set(lb) & set(la)):
        b, a = lb[name], la[name]
        if bool(b.get("on")) and not a.get("on"):
            out.append(("REGRESSION", name, _show(b), _show(a)))
        elif a.get("on") and not b.get("on"):
            out.append(("GAIN", name, _show(b), _show(a)))
        elif a.get("on") and b.get("on"):
            nb, na = b.get("modules"), a.get("modules")
            if name in COUNTED and isinstance(nb, int) and isinstance(na, int) and na != nb:
                out.append(("REGRESSION" if na < nb else "GAIN", name, _show(b), _show(a)))
            elif b.get("cfg") != a.get("cfg") and name not in ("speed_mode",):
                out.append(("CHANGE", name, _show(b), _show(a)))
            elif name == "speed_mode" and b.get("cfg") != a.get("cfg"):
                out.append(("CHANGE", name, _show(b), _show(a)))
    return out


def load_golden(path: Any) -> Optional[dict]:
    if not path:
        return None
    try:
        g = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit(f"--golden {path}: unreadable ({exc})") from None
    if not isinstance(g, dict) or not golden_cells(g):
        raise SystemExit(f"--golden {path}: not a lever golden (no cells)")
    return g


def golden_expect(golden: Optional[dict], fp: Optional[dict]) -> list:
    """[(golden cell id, runtime lever, expected on, expected cfg, exact, problem)] the golden predicts for this
    cell's profile x family. ``exact``: the golden cell decides the runtime lever by itself (H3 video Auto INT8
    attention, H3-Image's auto DiT scheme); the rest depend on load context (quantised Linears, offload, a race,
    compile deferred to a later image) and are reported as INFO. ``problem``: the cell exists in a format this reader
    does not understand (golden_diff reports it as INFO, never as a miss)."""
    if not golden or not fp or not fp.get("profile"):
        return []
    cells = golden_cells(golden)
    p, fam = fp["profile"], fp.get("family")
    lev = fp.get("levers") or {}
    out = []

    def cell(gid: str):
        if gid not in cells:
            return None, None
        return parse_golden_cell(cells[gid])

    def unparsed(gid, lever, why):
        out.append((gid, lever, None, None, False, why))

    if fam:
        key = f"{p}.{fam}.autoopt" + ("_offload" if fp.get("offload") else "")
        c, why = cell(key)
        if why:
            unparsed(key, "autoopt", why)
        elif c is not None:
            eng = set(c.get("engaged") or [])
            experts = c.get("experts")
            for item in AUTOOPT_OBSERVABLE:
                alias = {"cuda_graph": ("cuda_graph", "cuda_graph_after_placement")}.get(item, (item,))
                if experts:
                    eng_by = [any(a in e for a in alias) for e in experts]
                    if any(eng_by) and not all(eng_by):
                        # the golden itself has this step on some experts only: a per-expert loss, which the
                        # runtime status (the union over experts) cannot show either way
                        out.append((f"{key}.{item}", item, None, None, False,
                                    f"per-expert: {item} on {sum(eng_by)} of {len(eng_by)} experts in the golden"))
                        continue
                if any(a in eng for a in alias):
                    # never exact: Studio defers compile on some loads (a dense DiT compiles at the 3rd image)
                    out.append((f"{key}.{item}", item, True, None, False, None))
        if fam == "minimax-h3":
            gid = f"{p}.minimax-h3.int8_attn_auto"
            c, why = cell(gid)
            if why:
                unparsed(gid, "int8_attention", why)
            elif c is not None and not {"int8_attention", "attention_backend"} & set(fp.get("pinned", [])):
                out.append((gid, "int8_attention", c["on"], c.get("cfg"), True, None))
            gid = f"{p}.minimax-h3.sdpa_backend"
            c, why = cell(gid)
            if why:
                unparsed(gid, "attention_backend", why)
            elif c is not None and not (lev.get("int8_attention") or {}).get("on"):
                out.append((gid, "attention_backend", c["on"], c.get("cfg"), False, None))
        if fam == "minimax-h3-image":
            gid = f"{p}.minimax-h3-image.dit_scheme_auto"
            c, why = cell(gid)
            if why:
                unparsed(gid, "transformer_quant", why)
            elif c is not None and "transformer_quant" not in fp.get("pinned", []):
                out.append((gid, "transformer_quant", c["on"], c.get("cfg"), True, None))
    gid = f"{p}.any.int8_gemm.cutlass_prebuilt"
    c, why = cell(gid)
    if why:
        unparsed(gid, "int8_gemm_cutlass", why)
    elif c is not None and "int8_gemm_cutlass" in lev and \
            str((lev.get("transformer_quant") or {}).get("cfg")).startswith("int8"):
        out.append((gid, "int8_gemm_cutlass", c["on"], None, False, None))
    return out


def golden_diff(golden: Optional[dict], fp: Optional[dict]) -> list:
    """[(kind, golden cell, expected, got)]: GOLDEN_MISS where an exact golden lever is on and the runtime one is off
    (or engaged with another config), INFO for the context-dependent ones and for a golden cell in a format this
    reader does not understand, GOLDEN_EXTRA where the golden says off and the load engaged it. Levers the record has
    no source for are skipped."""
    out = []
    lev = (fp or {}).get("levers") or {}
    for gid, name, on, cfg, exact, problem in golden_expect(golden, fp):
        if problem:
            out.append(("INFO", gid, "per-expert engagement" if problem.startswith("per-expert")
                        else "unrecognised golden cell format", problem))
            continue
        got = lev.get(name)
        if got is None:
            continue
        want = ("on" + (f" [{cfg}]" if cfg is not None else "")) if on else "off"
        if on and not got.get("on"):
            out.append(("GOLDEN_MISS" if exact else "INFO", gid, want, _show(got)))
        elif not on and got.get("on"):
            out.append(("GOLDEN_EXTRA", gid, want, _show(got)))
        elif on and cfg is not None and name in ("transformer_quant", "attention_backend") and \
                str(got.get("cfg")) != str(cfg):
            out.append(("GOLDEN_MISS" if exact else "INFO", gid, want, _show(got)))
    return out


def cell_key(rec: dict) -> tuple:
    """What makes two rounds' cells the same cell: family, format, profile (card class), Studio tier, budget,
    frames / size. The Studio revision is NOT in it: that is what differs between rounds."""
    c = rec.get("cell") or {}
    arm = rec.get("arm") or (c.get("options") or {}).get("arm") or {}
    fp = (rec.get("engagement") or {}).get("fingerprint") or {}
    prof = fp.get("profile") or profile_for(rec.get("gpu"), rec.get("target"))[0]
    budget = (rec.get("target") or {}).get("simulated_budget_gib") or c.get("budget_gib")
    return (c.get("family") or c.get("card"), arm.get("format") or c.get("variant"), prof, arm.get("tier"),
            budget, c.get("width"), c.get("height"), c.get("frames"))


def key_label(k: tuple) -> str:
    fam, fmt, prof, tier, bud, w, h, fr = k
    size = f"{w}x{h}" + (f"x{fr}" if fr else "") if w else ""
    return " ".join(str(x) for x in (fam, fmt, prof, tier if tier not in (None, "default") else None,
                                      f"{bud:g} GiB" if bud else None, size) if x)


# ---------------------------------------------------------------------------------------- report sections
def _arm(rec: dict) -> dict:
    return rec.get("arm") or ((rec.get("cell") or {}).get("options") or {}).get("arm") or {}


def _rev(rec: dict) -> Optional[str]:
    return (rec.get("revisions") or {}).get("studio") or ((rec.get("cell") or {}).get("options") or {}).get("studio_src")


def studio_fingerprints(recs: list, golden: Optional[dict] = None) -> dict:
    """{(cell_key, arm label): [(record, fingerprint)]} over Studio records with a status (ok or not: a load that
    engaged a lever and then broke still says what engaged)."""
    out: dict = {}
    for item in recs:
        rec = item[1] if isinstance(item, tuple) else item
        if _arm(rec).get("stack") != "studio" and (rec.get("cell") or {}).get("backend") not in ("studio", "studio_http"):
            continue
        fp = record_fingerprint(rec, golden)
        if not fp or fp.get("levers") is None:
            continue
        out.setdefault((cell_key(rec), _arm(rec).get("label")), []).append((rec, fp))
    return out


def representative(items: list) -> tuple:
    """The fingerprint that stands for a cell's runs: the most common lever on/module set among its ok runs (else
    all runs); a cell whose runs disagree is reported (``split``)."""
    ok = [x for x in items if x[0].get("verdict") == "ok"] or items
    sig = lambda fp: json.dumps({k: [v.get("on"), v.get("modules")] for k, v in sorted(fp["levers"].items())})  # noqa: E731
    counts: dict = {}
    for rec, fp in ok:
        counts.setdefault(sig(fp), []).append((rec, fp))
    best = max(counts.values(), key = len)
    return best[0], len(counts) > 1


def lever_report(recs: list, golden: Optional[dict] = None, previous: Optional[list] = None) -> dict:
    """{"regressions": [line], "golden": [row], "previous": [row], "cells": n, "split": [cell]} for report.py's
    "Lever diff" section: (i) each Studio cell against the golden's prediction for its profile x family, (ii) each
    against the same cell (levers.cell_key + arm label) in a previous round's records."""
    cur = studio_fingerprints(recs, golden)
    out = {"regressions": [], "golden": [], "previous": [], "cells": len(cur), "split": [], "unprofiled": []}
    for (key, label), items in sorted(cur.items(), key = lambda kv: str(kv[0])):
        (rec, fp), split = representative(items)
        name = key_label(key) + (f" [{label}]" if label else "")
        if split:
            out["split"].append(name)
        if golden is not None:
            if not fp.get("profile"):
                out["unprofiled"].append(f"{name}: {fp.get('profile_how')}")
            for kind, gid, want, got in golden_diff(golden, fp):
                out["golden"].append({"cell": name, "kind": kind, "golden": gid, "expected": want, "got": got})
                if kind == "GOLDEN_MISS":
                    out["regressions"].append(f"GOLDEN MISS {name}: golden {gid} expects {want}, the load ran {got}")
    if previous is not None:
        prev = studio_fingerprints(previous, golden)
        for (key, label), items in sorted(cur.items(), key = lambda kv: str(kv[0])):
            if (key, label) not in prev:
                continue
            (rec, fp), _ = representative(items)
            (prec, pfp), _ = representative(prev[(key, label)])
            name = key_label(key) + (f" [{label}]" if label else "")
            for kind, lever, before, after in diff(pfp, fp):
                out["previous"].append({"cell": name, "kind": kind, "lever": lever, "before": before, "after": after,
                                        "before_rev": _rev(prec), "after_rev": _rev(rec)})
                if kind == "REGRESSION":
                    out["regressions"].append(f"REGRESSION {name}: {lever} {before} (Studio {_rev(prec)}) -> "
                                              f"{after} (Studio {_rev(rec)})")
        out["previous_cells"] = len(set(cur) & set(prev))
    return out


def _rel_spread(vals: list) -> Optional[float]:
    v = [x for x in vals if isinstance(x, (int, float))]
    if len(v) < 2:
        return None
    med = sorted(v)[len(v) // 2] if len(v) % 2 else (sorted(v)[len(v) // 2 - 1] + sorted(v)[len(v) // 2]) / 2
    return (max(v) - min(v)) / med if med else None


def _median(vals: list) -> Optional[float]:
    v = sorted(x for x in vals if isinstance(x, (int, float)))
    if not v:
        return None
    return v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2


PREFLIGHT_BAND_FLOOR = 0.02  # a 2-run A/A band narrower than 2% is not trusted as the noise floor


def step_s(rec: dict) -> Optional[float]:
    """New-prompt s/step of one run: the polled per-step median (from step 3), else the reported one."""
    t = rec.get("timing") or {}
    return t.get("step_s_polled_median") or rec.get("step_s_reported_median")


PREFLIGHT_CLOCK_TOL = 0.03  # the report's clock rule: base and head SM clocks within 3%
# a back-to-back run whose longest idle gap between two requests is longer than this did not reproduce the tester's
# cadence (its bench.py: 0.00-0.06 s; Studio starts idle-time work such as the deferred CUTLASS race after 2 s)
PREFLIGHT_MAX_GAP_S = 1.0


def timed_kernel_checks(by_role: dict) -> tuple:
    """(flags, undecided, summary) from the runs' timed-render evidence (run_cell: cadence, timed_kernels,
    verdict_caches; timed_kernels.py). Runs planned without a cadence (older preflights) are not checked."""
    import timed_kernels as TK  # noqa: PLC0415

    flags, undecided, summary = [], [], {}
    runs = {role: [r for r, _ in by_role.get(role) or []] for role in ("base", "head")}
    if not any(((r.get("cell") or {}).get("options") or {}).get("cadence") for rs in runs.values() for r in rs):
        return flags, undecided, summary
    evs: dict = {}
    for role, rs in runs.items():
        evs[role] = []
        for r in rs:
            if r.get("verdict") not in ("ok", None) and not r.get("timed_kernels"):
                continue  # a broken run is BROKEN already
            ev = r.get("timed_kernels")
            cad = r.get("cadence") or {}
            vc = r.get("verdict_caches") or {}
            pf = ((r.get("cell") or {}).get("options") or {}).get("preflight") or {}
            if vc.get("state") != "empty":
                undecided.append(f"{role}: verdict caches not proven empty at start ({vc.get('state') or 'not recorded'}"
                                 + (f": {vc.get('left')}" if vc.get("left") else "") + ")")
            if cad.get("mode") == "back_to_back" and (cad.get("max_gap_s") or 0) > PREFLIGHT_MAX_GAP_S:
                flags.append(f"CADENCE {role}: {cad['max_gap_s']:.2f} s idle between two requests (back to back "
                             f"needs <= {PREFLIGHT_MAX_GAP_S:.1f} s)")
                undecided.append(f"{role}: not back to back")
            if pf.get("n_new") and (cad.get("timed_renders") or 0) < int(pf["n_new"]):
                undecided.append(f"{role}: {cad.get('timed_renders')} timed render(s), the tester runs {pf['n_new']}")
            if not ev or ev.get("incomplete"):
                undecided.append(f"{role}: no timed-render kernel evidence ({(ev or {}).get('incomplete') or 'none'})")
                continue
            evs[role].append(ev)
            if role == "head":
                for p in TK.problems(ev):
                    flags.append(f"TIMED KERNEL head: {p}")
    for role in ("base", "head"):
        summary[role] = sorted({TK.describe(e) for e in evs[role]})
    if evs["base"] and evs["head"]:
        base_rep = max(evs["base"], key = lambda e: (TK.GEMM_RANK.get(e.get("gemm"), -1),
                                                      (e.get("attention") or {}).get("int8_steps") or 0))
        lost = sorted({x for h in evs["head"] for x in TK.compare(base_rep, h)})
        flags += [f"KERNEL LOST ON HEAD {x}" for x in lost]
    return list(dict.fromkeys(flags)), list(dict.fromkeys(undecided)), summary


def _verdict(item) -> str:
    """The effective verdict of a report.load_records tuple (schema-validated: an ok record that fails validation is
    VOID there), else the record's own."""
    if isinstance(item, tuple) and len(item) >= 3:
        return str(item[2])
    rec = item[1] if isinstance(item, tuple) else item
    return str(rec.get("verdict"))


def preflight_rows(recs: list, golden: Optional[dict] = None) -> list:
    """One row per preflight comparison (tester workload x card): base vs head lever fingerprint and s/step.
    ``flags``: "LOST ON HEAD <lever>" (a lever base engaged that head does not), "LOST ON BASE <lever>" (head
    engages a lever base lacked: what the tester's last round ran without), "SLOWER x%" (head s/step above base by
    more than the base arm's A/A band), "BROKEN <role> k/n" (ANY run of the arm without an ok record), "UNMATCHED"
    (the runs did not all share one VM and one GPU UUID), "CLOCKS" (base and head SM clocks more than 3% apart).
    Fail closed: timing is decided only when every run is ok on one VM + GPU, the base arm has 2+ ok runs for its
    A/A band and the clocks match; anything else is UNDECIDED and, like a head loss, blocks the hand-over."""
    groups: dict = {}
    for item in recs:
        rec = item[1] if isinstance(item, tuple) else item
        opts = (rec.get("cell") or {}).get("options") or {}
        role = opts.get("preflight_role")
        if not role:
            continue
        groups.setdefault(_arm(rec).get("comparison") or str(cell_key(rec)), {}).setdefault(role, []).append(
            (rec, _verdict(item)))
    rows = []
    for cmp_id, by_role in sorted(groups.items()):
        anyrec = next(iter(next(iter(by_role.values()))))[0]
        pf = ((anyrec.get("cell") or {}).get("options") or {}).get("preflight") or {}
        c = anyrec.get("cell") or {}
        row = {"comparison": cmp_id, "workload": pf.get("workload"), "label": pf.get("label"),
               "target": (anyrec.get("target") or {}).get("name"), "size": f"{c.get('width')}x{c.get('height')}"
               + (f"x{c.get('frames')}" if c.get("frames") else ""), "steps": c.get("steps"), "flags": []}
        fps, undecided = {}, []
        every = [r for lst in by_role.values() for r, _ in lst]
        places = sorted({(str((r.get("target") or {}).get("vm_id")), str((r.get("gpu") or {}).get("uuid")))
                         for r in every})
        row["places"] = places
        if len(places) != 1 or any(v in ("None", "") for v in places[0]):
            row["flags"].append(f"UNMATCHED: runs on {len(places)} VM / GPU UUID pair(s) {places[:4]} (one VM and "
                                "one GPU UUID required)")
            undecided.append("runs not on one VM + GPU UUID")
        for role in ("base", "head"):
            lst = by_role.get(role) or []
            rs = [r for r, _ in lst]
            ok = [r for r, v in lst if v == "ok"]
            vals = [step_s(r) for r in ok]
            row[role] = {"n_ok": len(ok), "n": len(rs), "step_s": _median(vals), "aa": _rel_spread(vals),
                         "rev": next((_rev(r) for r in rs if _rev(r)), None),
                         "sm_mhz": _median([(r.get("telemetry") or {}).get("sm_mhz_mean") for r in ok]),
                         "errors": sorted({str(r.get("reason") or v)[:160] for r, v in lst if v != "ok"})}
            items = [(r, record_fingerprint(r, golden)) for r in rs]
            items = [(r, f) for r, f in items if f and f.get("levers") is not None]
            if items:
                (_, fp), split = representative(items)
                fps[role] = fp
                lv = fp["levers"]
                ia, gm = lv.get("int8_attention") or {}, lv.get("int8_gemm") or {}
                row[role]["levers"] = {
                    "int8_attention": _show(ia) if ia else None,
                    "attention_backend": (lv.get("attention_backend") or {}).get("cfg"),
                    "compiled": (lv.get("compiled") or {}).get("on"), "cuda_graph": (lv.get("cuda_graph") or {}).get("on"),
                    "transformer_quant": (lv.get("transformer_quant") or {}).get("cfg"),
                    "text_encoder_quant": (lv.get("text_encoder_quant") or {}).get("cfg"),
                    "int8_gemm": _show(gm) if gm else None, "split": split}
                row["profile"] = fp.get("profile")
            if not rs or len(ok) < len(rs):
                row["flags"].append(f"BROKEN {role} {len(rs) - len(ok)}/{len(rs)}" if rs else f"BROKEN {role} (no run)")
                undecided.append(f"{role}: {len(ok)} of {len(rs)} runs ok")
        tk_flags, tk_undecided, row["timed_kernels"] = timed_kernel_checks(by_role)
        row["flags"] += tk_flags
        undecided += tk_undecided
        if "base" in fps and "head" in fps:
            row["lever_diff"] = diff(fps["base"], fps["head"])
            for kind, lever, before, after in row["lever_diff"]:
                if kind == "REGRESSION":
                    row["flags"].append(f"LOST ON HEAD {lever}: {before} -> {after}")
                elif kind == "GAIN":
                    row["flags"].append(f"LOST ON BASE {lever}: base {before}, head {after}")
            if golden is not None:
                row["golden_head"] = golden_diff(golden, fps["head"])
                for kind, gid, want, got in row["golden_head"]:
                    if kind == "GOLDEN_MISS":
                        row["flags"].append(f"GOLDEN MISS head {gid}: expects {want}, got {got}")
        b, h = row.get("base", {}).get("step_s"), row.get("head", {}).get("step_s")
        # the A/A band is the BASE arm's own spread (the build the tester already measured), never head's
        aa = row.get("base", {}).get("aa")
        row["band"] = None if aa is None else max(aa, PREFLIGHT_BAND_FLOOR)
        if aa is None:
            undecided.append("no A/A band: fewer than 2 ok base runs")
        mb, mh = row.get("base", {}).get("sm_mhz"), row.get("head", {}).get("sm_mhz")
        if mb and mh and abs(mh / mb - 1.0) > PREFLIGHT_CLOCK_TOL:
            row["flags"].append(f"CLOCKS: base {mb:.0f} MHz vs head {mh:.0f} MHz (more than "
                                f"{PREFLIGHT_CLOCK_TOL:.0%} apart)")
            undecided.append("SM clocks more than 3% apart")
        elif not (mb and mh):
            undecided.append("SM clocks not recorded")
        row["delta"] = (h / b - 1.0) if b and h else None
        if undecided:
            row["timing"] = "UNDECIDED (" + "; ".join(undecided) + ")"
        elif row["delta"] is None:
            row["timing"] = "UNAVAILABLE"
        elif row["delta"] > row["band"]:
            row["timing"] = "SLOWER"
            row["flags"].append(f"SLOWER {row['delta'] * 100:+.1f}% s/step (base A/A band {row['band'] * 100:.1f}%)")
        elif row["delta"] < -row["band"]:
            row["timing"] = "FASTER"
        else:
            row["timing"] = "TIE"
        row["verdict"] = "FLAG" if row["flags"] or row["timing"].startswith(("UNDECIDED", "UNAVAILABLE")) else "PASS"
        row["blocks_handover"] = row["timing"].startswith(("UNDECIDED", "UNAVAILABLE")) or any(
            f.startswith(("LOST ON HEAD", "SLOWER", "BROKEN", "GOLDEN MISS head", "UNMATCHED", "CLOCKS",
                          "KERNEL LOST ON HEAD", "TIMED KERNEL head", "CADENCE"))
            for f in row["flags"])
        rows.append(row)
    return rows


def preflight_markdown(rows: list) -> list:
    """The table a human reads in two minutes before a build goes to the tester."""
    if not rows:
        return []
    base = next((r["base"].get("rev") for r in rows if r.get("base", {}).get("rev")), "?")
    head = next((r["head"].get("rev") for r in rows if r.get("head", {}).get("rev")), "?")
    out = [f"## Preflight: Studio base {base} vs head {head}", "",
           "One row per tester workload x card. Levers from each load's fingerprint (levers.py); s/step = new-prompt "
           "polled median of the timed renders over fresh-process runs (B H H B), each at the tester's cadence (cold "
           "render, its warm-ups and timed renders back to back) from an empty Studio home; the A/A band is the "
           "base arm's 2-run spread (2% floor). \"timed:\" = the int8 GEMM and INT8 attention that served the timed "
           "renders, from the server log between the first and last timed request (timed_kernels.py). Timing is "
           "decided only when every run is ok on one VM and GPU UUID with SM clocks within 3%. **blocks hand-over** = "
           "head lost a lever (at load or at the timed renders), starved a deferred kernel race, is slower, any run "
           "broke, or timing is UNDECIDED (report.py then exits 4).", "",
           "| workload | card | size, steps | base levers | head levers | base s/step | head s/step | delta (band) | "
           "verdict | flags |", "|---|---|---|---|---|---:|---:|---|---|---|"]

    def lv(x: dict) -> str:
        L = x.get("levers") or {}
        if not L:
            return "UNAVAILABLE"
        parts = [f"INT8 attn {L.get('int8_attention') or 'n/a'}", f"attn {L.get('attention_backend') or '?'}",
                 "compiled" if L.get("compiled") else ("eager" if L.get("compiled") is False else "compile ?"),
                 *(["CUDA graph"] if L.get("cuda_graph") else []), f"DiT {L.get('transformer_quant') or 'dense'}",
                 f"TE {L.get('text_encoder_quant') or 'dense'}"]
        if L.get("int8_gemm"):
            parts.append(f"GEMM {L['int8_gemm']}")
        return "; ".join(parts)

    def tk(r: dict, role: str) -> str:
        t = (r.get("timed_kernels") or {}).get(role)
        return f"<br>timed: {' / '.join(t)}" if t else ""

    def fs(v):
        return "UNAVAILABLE" if v is None else f"{v:.4f}"

    for r in rows:
        b, h = r.get("base", {}), r.get("head", {})
        d = r.get("delta")
        delta = "UNAVAILABLE" if d is None else f"{d * 100:+.1f}% ({(r.get('band') or 0) * 100:.1f}%) {r['timing']}"
        verdict = r["verdict"] + (" (blocks hand-over)" if r.get("blocks_handover") else "")
        out.append(f"| {r.get('workload')} {r.get('label') or ''} | {r.get('target')} ({r.get('profile') or '?'}) | "
                   f"{r['size']}, {r.get('steps')} | {lv(b)}{tk(r, 'base')} | {lv(h)}{tk(r, 'head')} | {fs(b.get('step_s'))} ({b.get('n_ok')}/{b.get('n')}) | "
                   f"{fs(h.get('step_s'))} ({h.get('n_ok')}/{h.get('n')}) | {delta} | {verdict} | "
                   f"{'<br>'.join(r['flags']) or '-'} |")
    errs = [f"- {r['comparison']} {role}: {e}" for r in rows for role in ("base", "head")
            for e in (r.get(role) or {}).get("errors") or []]
    if errs:
        out += ["", "Runs without an ok record:", *errs]
    return out + [""]


def lever_markdown(lr: dict, golden_path: Optional[str], prev_path: Optional[str]) -> list:
    if not lr or (golden_path is None and prev_path is None):
        return []
    out = ["## Lever diff", "",
           f"{lr['cells']} Studio cell(s) fingerprinted. Golden: {golden_path or 'not given'}; previous round: "
           f"{prev_path or 'not given'}" + (f" ({lr.get('previous_cells', 0)} cell(s) matched)" if prev_path else "")
           + ".", ""]
    if lr.get("golden"):
        out += ["| cell | kind | golden cell | golden | this load |", "|---|---|---|---|---|"]
        out += [f"| {g['cell']} | {g['kind']} | {g['golden']} | {g['expected']} | {g['got']} |" for g in lr["golden"]]
        out.append("")
    elif golden_path:
        out += ["Every golden lever this record set can observe matches.", ""]
    if lr.get("unprofiled"):
        out += ["No guard profile for: " + "; ".join(lr["unprofiled"]), ""]
    if prev_path:
        if lr.get("previous"):
            out += ["| cell | kind | lever | previous | now |", "|---|---|---|---|---|"]
            out += [f"| {p['cell']} | {p['kind']} | {p['lever']} | {p['before']} (Studio {p['before_rev']}) | "
                    f"{p['after']} (Studio {p['after_rev']}) |" for p in lr["previous"]]
        else:
            out.append("No lever differs from the previous round on the matched cells.")
        out.append("")
    if lr.get("split"):
        out += ["Runs of one cell that engaged different levers: " + "; ".join(lr["split"]), ""]
    return out
