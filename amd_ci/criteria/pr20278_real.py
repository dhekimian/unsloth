#!/usr/bin/env python3
"""Criteria for #20278, REAL device OOM only (probes/pr20278_probe.py --only rdna_real).

The device is filled with torch ballast, then never-loaded Triton specialisations (rotate+quant K=8192, int8 GEMM
K=4128 EVEN_K False) are launched on a full device. A real HIP OOM has to surface from the Triton launch:
base_shows_defect: at least one of the two launches hit an OOM-type error that base swallowed: the path is marked
  broken with an out-of-memory message (stock int8 maths from then on).
head_is_fixed: every launch whose error was OOM-type raised torch.cuda.OutOfMemoryError, nothing marked broken, and
  after freeing the ballast the next GEMM and rotate+quant both launch Triton.
If this runner's HIP runtime does not return OOM at a Triton launch on a full device, the base cannot show it: VOID.
"""

from __future__ import annotations

TITLE = "gfx1151: #20278 REAL device OOM at the RDNA Triton launch (ballast)"
MODE = "differential"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "windows", "nvidia", "discrete_gpu"]


def _st(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _r(state):
    return state.get("rdna_real") or {}


def _oomish(text):
    t = str(text or "").lower()
    return "out of memory" in t or "hiperroroutofmemory" in t


def gates(obs):
    st = _st(obs)
    return [
        ("runner is gfx1151 with ROCm torch in every state",
         all(v.get("arch") == "gfx1151" and v.get("hip") for v in st.values()),
         ", ".join(f"{k}={v.get('arch')} hip={v.get('hip')}" for k, v in st.items())),
        ("real-OOM child ran to the end in every state",
         all("fatal" not in _r(v) and _r(v).get("prepare") is True and "after_next" in _r(v) for v in st.values()),
         "; ".join(f"{k}: {str(_r(v).get('fatal', 'ok'))[:200]}" for k, v in st.items())),
    ]


def table(obs):
    rows = []
    for k, v in _st(obs).items():
        r = _r(v)
        rows.append(f"- {k}: total={r.get('total_gib')} GiB free_before={r.get('free_before_gib')} GiB "
                    f"ballast={r.get('ballast_gib')} GiB stop={r.get('fill_stop')} "
                    f"free_after_fill={r.get('free_after_fill_mib')} MiB host_avail={r.get('host_avail_before_gib')}->"
                    f"{r.get('host_avail_after_fill_gib')} GiB fill_s={r.get('fill_s')}")
        rows.append(f"  - rotq_full={r.get('rotq_full')} after={r.get('after_rotq_full')}")
        rows.append(f"  - mm_full={r.get('mm_full')} after={r.get('after_mm_full')}")
        rows.append(f"  - next_mm={r.get('next_mm')} next_rotq={r.get('next_rotq')} after={r.get('after_next')}")
    return "\n".join(rows)


def _cases(r):
    return [(r.get("rotq_full") or {}, r.get("after_rotq_full") or {}),
            (r.get("mm_full") or {}, r.get("after_mm_full") or {})]


def base_shows_defect(base):
    for call, after in _cases(_r(base)):
        # marked broken by an OOM-type launch error (the stock fallback may then OOM on its own: still the defect)
        if _oomish(after.get("broken")):
            return True
    return False


def head_is_fixed(head):
    r = _r(head)
    hit = False
    for call, after in _cases(r):
        exc = call.get("exc") or {}
        if after.get("broken"):
            return False
        if exc and _oomish(exc.get("msg")):
            hit = True
            if exc.get("type") != "OutOfMemoryError":
                return False
    nm, nr = r.get("next_mm") or {}, r.get("next_rotq") or {}
    return (hit and nm.get("exc") is None and nm.get("triton_launches", 0) >= 1
            and nr.get("exc") is None and nr.get("triton_launches", 0) >= 1)
