#!/usr/bin/env python3
"""Criteria for unslothai/unsloth #20278 on gfx1151 (probes/pr20278_probe.py). base = 94560e0a00^, head = 94560e0a00.

Defect at base (every part must show it, else VOID):
  R1 raced   an injected HIP OOM on the decided race winner's launch is swallowed: the tile is rejected
             (race rejected >= 1), no OutOfMemoryError reaches the caller
  R2 today   the same OOM on today's tile marks the RDNA Triton path broken (stock int8 maths from now on),
             no OutOfMemoryError reaches the caller
  R3 rotq    the same OOM in rotate+quant marks the path broken, no OutOfMemoryError
  V  h3      ROCm max tier engages LEVER_FP16_ACCUM and allow_fp16_accumulation reads True during decode
Fixed at head: R1-R3 raise torch.cuda.OutOfMemoryError, broken stays None, rejected stays 0, the winner is kept, and
the next normal call launches the Triton kernel and matches the fp64 reference; V: fp16_accum not engaged, the flag
reads False at every sample during decode, decode output finite.
The real (ballast) OOM attempt is reported, not judged: whether this APU's HIP runtime returns OOM at a Triton launch
is not something the PR controls.
"""

from __future__ import annotations

TITLE = "gfx1151: #20278 RDNA int8 GEMM HIP OOM routing + H3 VAE ROCm max tier without fp16 accumulation"
MODE = "differential"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "windows", "nvidia", "discrete_gpu"]


def _st(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _sc(state, name):
    return (state.get("rdna_injected") or {}).get("scenarios", {}).get(name, {})


def _oom_raised(s):
    e = (s.get("oom_call") or {}).get("exc") or {}
    return e.get("type") == "OutOfMemoryError"


def _next_ok(s, mm = True):
    n = s.get("next_call") or {}
    if n.get("exc") is not None or n.get("triton_launches", 0) < 1:
        return False
    return bool(n.get("matches_fp64_ref")) if mm else (n.get("max_code_diff", 9) <= 1 and n.get("scales_close"))


def rdna_parts(state):
    r1, r2, r3 = _sc(state, "raced"), _sc(state, "today"), _sc(state, "rotq")
    base = {
        "R1 raced: tile rejected, OOM swallowed": r1.get("injected") == 1 and not _oom_raised(r1)
        and (r1.get("after_oom") or {}).get("rejected", 0) >= 1,
        "R2 today: path marked broken, OOM swallowed": r2.get("injected") == 1 and not _oom_raised(r2)
        and bool((r2.get("after_oom") or {}).get("broken")),
        "R3 rotq: path marked broken, OOM swallowed": r3.get("injected") == 1 and not _oom_raised(r3)
        and bool((r3.get("after_oom") or {}).get("broken")),
    }
    head = {
        "R1 raced: OutOfMemoryError, no reject, winner kept, next call on the winner tile":
            r1.get("injected") == 1 and _oom_raised(r1) and (r1.get("after_oom") or {}).get("rejected") == 0
            and r1.get("pick_after_oom") == r1.get("winner") and r1.get("next_call_winner_tile_calls", 0) >= 1
            and _next_ok(r1) and not (r1.get("after_next") or {}).get("broken"),
        "R2 today: OutOfMemoryError, not broken, next call on Triton": r2.get("injected") == 1 and _oom_raised(r2)
            and not (r2.get("after_oom") or {}).get("broken") and _next_ok(r2)
            and not (r2.get("after_next") or {}).get("broken"),
        "R3 rotq: OutOfMemoryError, not broken, next call on Triton": r3.get("injected") == 1 and _oom_raised(r3)
            and not (r3.get("after_oom") or {}).get("broken") and _next_ok(r3, mm = False)
            and not (r3.get("after_next") or {}).get("broken"),
    }
    return base, head


def h3_parts(state):
    h = state.get("h3") or {}
    f = h.get("flag_during_decode") or {}
    base = {"V: fp16_accum engaged and flag True during decode":
            bool(h.get("fp16_accum_engaged")) and f.get("n", 0) > 0 and f.get("true", 0) > 0}
    head = {"V: fp16_accum not engaged, flag False at every decode sample, output finite":
            "fatal" not in h and not h.get("fp16_accum_engaged") and f.get("n", 0) > 0 and f.get("true", 1) == 0
            and bool(h.get("out_finite"))}
    return base, head


def gates(obs):
    st = _st(obs)
    out = [("runner is gfx1151 with ROCm torch in every state",
             all(v.get("arch") == "gfx1151" and v.get("hip") for v in st.values()),
             ", ".join(f"{k}={v.get('arch')} hip={v.get('hip')} torch={v.get('torch')}" for k, v in st.items()))]
    out.append(("each state imports its own tree (head has _raise_if_oom and fp16_accum in _HIP_SKIPPED_LEVERS)",
                (st.get("base", {}).get("rdna_injected") or {}).get("has_raise_if_oom") is False
                and (st.get("head", {}).get("rdna_injected") or {}).get("has_raise_if_oom") is True
                and "fp16_accum" not in (st.get("base", {}).get("h3") or {}).get("hip_skipped_levers", ["?"])
                and "fp16_accum" in (st.get("head", {}).get("h3") or {}).get("hip_skipped_levers", []),
                "; ".join(f"{k}: {(v.get('rdna_injected') or {}).get('module_file')} | "
                          f"{(v.get('h3') or {}).get('module_file')}" for k, v in st.items())))
    out.append(("RDNA Triton path prepared and H3 child ran in every state",
                all((v.get("rdna_injected") or {}).get("prepare") is True and "fatal" not in (v.get("h3") or {})
                    and "fatal" not in (v.get("rdna_injected") or {}) for v in st.values()),
                "; ".join(f"{k}: prepare={(v.get('rdna_injected') or {}).get('prepare')} "
                          f"rdna_fatal={str((v.get('rdna_injected') or {}).get('fatal', 'ok'))[:150]} "
                          f"h3_fatal={str((v.get('h3') or {}).get('fatal', 'ok'))[:200]}" for k, v in st.items())))
    return out


def table(obs):
    st = _st(obs)
    rows = ["| state | check | holds |", "|---|---|---|"]
    for name, v in st.items():
        rb, rh = rdna_parts(v)
        hb, hh = h3_parts(v)
        for k, ok in {**rb, **hb}.items():
            rows.append(f"| {name} | (defect) {k} | {ok} |")
        for k, ok in {**rh, **hh}.items():
            rows.append(f"| {name} | (fixed) {k} | {ok} |")
    rows.append("")
    for name, v in st.items():
        for sc in ("raced", "today", "rotq"):
            s = _sc(v, sc)
            rows.append(f"- {name} {sc}: oom_call={s.get('oom_call')}, after_oom={s.get('after_oom')}, "
                        f"next={s.get('next_call')}, natural_pick={s.get('natural_pick')}, "
                        f"seeded={s.get('seeded_pick')}")
        r = v.get("rdna_real") or {}
        rows.append(f"- {name} real ballast: fill={r.get('ballast_gib')} GiB stop={r.get('fill_stop')} "
                    f"free_after={r.get('free_after_fill_mib')} MiB rotq_full={r.get('rotq_full')} "
                    f"mm_full={r.get('mm_full')} after_mm_full={r.get('after_mm_full')} "
                    f"next_mm={r.get('next_mm')} fatal={str(r.get('fatal', 'ok'))[:200]}")
        h = v.get("h3") or {}
        rows.append(f"- {name} h3: engaged={h.get('engaged')} consumer={h.get('is_consumer_gpu')} "
                    f"flag_during={h.get('flag_during_decode')} flag_after={h.get('flag_after')} "
                    f"vs_fp32={h.get('vs_fp32')} decode={h.get('decode_time')} fp32_ref={h.get('fp32_ref_time')} "
                    f"cross={h.get('cross')} sha={h.get('sha256')} wsum={h.get('weight_checksum')}")
    return "\n".join(rows)


def base_shows_defect(base):
    rb, _ = rdna_parts(base)
    hb, _ = h3_parts(base)
    return all(rb.values()) and all(hb.values())


def head_is_fixed(head):
    _, rh = rdna_parts(head)
    _, hh = h3_parts(head)
    return all(rh.values()) and all(hh.values())
