#!/usr/bin/env python3
"""Criteria (diagnostic) for probes/wnan_probe.py: Qwen-Image-2.1 1024 Auto on gfx1151, one variable per arm.
Fixed before the run: every arm loaded (gate) and rendered at least once (a render that raised counts); the defect
is reproduced when the control arm (`*_ctl`) has a render that raised "NaN or infinite latents". The verdict label
REGRESSION here reads "defect reproduced in the control arm"; the table is the finding (per arm: NaN count / renders,
first non-finite site from the trace arms)."""

from __future__ import annotations

TITLE = "Windows gfx1151 Qwen-Image-2.1 NaN latents: per-variable arms"
MODE = "regression"
NEEDS = ["gpu", "rocm", "windows"]


def _arms(obs):
    return ((obs.get("head") or {}).get("arms") or {})


def _rows(rec):
    return list(rec.get("warm") or []) + list(rec.get("renders") or [])


def gates(obs: dict) -> list:
    h = obs.get("head") or {}
    out = [("gfx1151", str((h.get("env") or {}).get("arch") or "").startswith("gfx1151"), str(h.get("env")))]
    for tag, rec in _arms(obs).items():
        rows = _rows(rec)
        out.append((f"{tag}: loaded and rendered", rec.get("load_s") is not None and bool(rows),
                    f"verdict {rec.get('verdict')} rc {rec.get('rc')} renders {len(rows)} "
                    f"error {(rec.get('error') or '')[:300]}"))
    return out


def head_is_worse(base: dict, head: dict) -> tuple:
    arms = (head or {}).get("arms") or {}
    ctl = [r for r in arms.values() if r.get("arm") == "ctl"]
    nan = sum(1 for r in ctl for x in _rows(r) if x.get("nonfinite"))
    return nan > 0, f"control arm NaN renders: {nan}"


def table(obs: dict) -> str:
    h = obs.get("head") or {}
    L = [f"env {h.get('env')} tree {h.get('tree_sha')} base tree {h.get('base_tree_sha')}"]
    for tag, rec in _arms(obs).items():
        rows = _rows(rec)
        nan = [x.get("i") for x in rows if x.get("nonfinite")]
        err = [x.get("i") for x in rows if not x.get("ok") and not x.get("nonfinite")]
        st = rec.get("status") or {}
        L.append(f"{tag}: load {rec.get('load_s')} s, renders {len(rows)}, NaN at {nan}, other errors at {err}, "
                 f"sha {[str(x.get('sha'))[:12] for x in rows]}, walls {[x.get('wall_s') for x in rows]}, "
                 f"pick tq={st.get('transformer_quant')} teq={st.get('text_encoder_quant')} "
                 f"attn={st.get('attention_backend')} optims={st.get('speed_optims')} env {rec.get('arm_env')}")
        for x in rows:
            tr = x.get("trace")
            if tr:
                L.append(f"   r{x.get('i')} first_nonfinite {tr.get('first_nonfinite')} engaged {x.get('trace_engaged')}")
                L.append("      " + str([(c.get("call"), c.get("t"), c.get("blk_max"), c.get("attn_out_max"),
                                          c.get("nonfinite")) for c in tr.get("per_call") or []])[:1500])
        if rec.get("verdict") != "ok":
            L.append(f"   error {(rec.get('error') or '')[:500]}")
    return "```\n" + "\n".join(L) + "\n```"
