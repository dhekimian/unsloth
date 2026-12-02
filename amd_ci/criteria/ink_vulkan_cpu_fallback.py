#!/usr/bin/env python3
"""Criteria: Inkling-2-Mini MoE experts fall back to the CPU on Vulkan (b12818+ bases), Windows gfx1151.

States (lib/ink_states.py): base = b12858-mix-86f7dbf release as shipped; head = the same release with its
ggml-vulkan.dll rebuilt from the release's pinned ggml sources + ggml-org #29791 (scaled matmul on Vulkan);
ctl_rebuilt = the same rebuild WITHOUT #29791 (proves the DLL swap itself changes nothing);
ref_b12776 = b12776-mix-ef2df21 (user's good build); b12827 = b12827-mix-034de92.

Defect = any MUL_MAT_ID node scheduled on the CPU in the ~560-token prefill, or the Vulkan0 model buffer below
90% of the reference build's. Fixed = neither. Extra states are judged against what they are expected to be:
ref_b12776 clean, b12827 and ctl_rebuilt defective (controls).
"""

from __future__ import annotations

TITLE = "Inkling-2-Mini Vulkan CPU fallback: b12858-mix (base) vs b12858-mix + ggml-org #29791 (head), Windows gfx1151"
MODE = "differential"
NEEDS = ["gpu", "integrated_gpu", "windows"]
_OBS: dict = {}
EXPECT_DEFECT = {"b12827": True, "ctl_rebuilt": True, "ref_b12776": False}


def _states(obs):
    return {n: s for n, s in obs.items() if not n.startswith("_") and isinstance(s, dict)}


def _vk_mib(s):
    return sum(v for k, v in (((s.get("sched") or {}).get("gpu_bufs_mib")) or {}).items() if k.startswith("Vulkan0"))


def _defect(s):
    sc = s.get("sched") or {}
    mmid = (sc.get("cpu_ops") or {}).get("MUL_MAT_ID", 0)
    ref = _OBS.get("ref_b12776") or {}
    ref_mib = _vk_mib(ref) if ref else 0
    small = bool(ref_mib) and _vk_mib(s) < 0.9 * ref_mib
    return (mmid > 0 or small), f"CPU MUL_MAT_ID nodes {mmid}, Vulkan0 model buffer {_vk_mib(s):.0f} MiB (ref {ref_mib:.0f})"


def gates(obs):
    _OBS.clear()
    _OBS.update(obs)
    st = _states(obs)
    out = [("every state lists a Radeon Vulkan device",
            bool(st) and all(any("Radeon" in d for d in (s.get("devices") or [])) for s in st.values()),
            "; ".join(f"{n}: {(s.get('devices') or s.get('notes'))}" for n, s in st.items())[:900]),
           ("every planned probe finished in every state",
            all(s.get("_probe_rc") == 0 and set(s.get("probes_planned") or []) <= set(s.get("probes_done") or [])
                for s in st.values()),
            "; ".join(f"{n}: done {s.get('probes_done')} notes {s.get('notes')}" for n, s in st.items())[:1500]),
           ("the reference build loaded the model on Vulkan0 (> 10 GiB)",
            _vk_mib(obs.get("ref_b12776") or {}) > 10240, f"{_vk_mib(obs.get('ref_b12776') or {}):.0f} MiB"),
           ("head and ctl_rebuilt run a swapped DLL that differs from each other and from the release",
            len({(obs.get(n) or {}).get("ggml_vulkan_dll_sha") for n in ("base", "head", "ctl_rebuilt")}) == 3,
            ", ".join(f"{n}={(obs.get(n) or {}).get('ggml_vulkan_dll_sha')}" for n in ("base", "head", "ctl_rebuilt")))]
    return out


def _bench(s, n_prompt, n_gen):
    for r in ((s.get("bench") or {}).get("rows") or []):
        if r.get("n_prompt") == n_prompt and r.get("n_gen") == n_gen:
            return r.get("avg_ts")
    return None


def _srv(s, key):
    rq = [r for r in ((s.get(key) or {}).get("requests") or []) if "error" not in r]
    if not rq:
        return "-"
    r = rq[-1]
    acc = f", acc {r['draft_n_accepted']}/{r['draft_n']}" if r.get("draft_n") else ""
    return f"{r.get('gen_tps') or 0:.1f} t/s, cpu {r.get('cpu_util_cores')} cores{acc}"


def table(obs):
    rows = ["| state | release | vk dll | Vulkan0 MiB | CPU nodes/graph (p512) | CPU ops (p512) | splits | pp512 | pp8192 | tg128 | server plain | server DSpark | DSpark CPU ops | drafter bufs |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, s in _states(obs).items():
        sc = s.get("sched") or {}
        ds = s.get("dsched") or {}
        drafter = [b for b in ((s.get("server_dspark") or {}).get("buffers") or [])][-2:]

        def f(x):
            return f"{x:.1f}" if isinstance(x, (int, float)) else "-"

        rows.append(f"| {n} | {s.get('release')} | {s.get('ggml_vulkan_dll_sha')} | {_vk_mib(s):.0f} | "
                    f"{sc.get('cpu_nodes_per_graph_max')} | {sc.get('cpu_ops')} | {sc.get('max_splits')} | "
                    f"{f(_bench(s, 512, 0))} | {f(_bench(s, 8192, 0))} | {f(_bench(s, 0, 128))} | "
                    f"{_srv(s, 'server_plain')} | {_srv(s, 'server_dspark')} | {ds.get('cpu_ops')} | {drafter} |")
    return "\n".join(rows)


def base_shows_defect(base):
    return _defect(base)


def head_is_fixed(head):
    bad, why = _defect(head)
    return (not bad), why


def state_is_fixed(name, obs):
    if name not in EXPECT_DEFECT:
        return None
    bad, why = _defect(obs)
    want = EXPECT_DEFECT[name]
    return (bad == want), f"{'control, defect expected' if want else 'reference, clean expected'}: {why}"
