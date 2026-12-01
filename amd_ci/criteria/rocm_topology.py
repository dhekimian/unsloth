"""Criteria: on a ROCm torch the block swap gate must not refuse ROCm itself, and the GPU link probe must answer
from KFD's topology (NVML never answers on ROCm, so the base planner can never pick the streamed layout)."""

from __future__ import annotations

TITLE = "UNSLOTH_PARALLEL=auto block swap gate and GPU link probe on ROCm"
MODE = "differential"
NEEDS = ["gpu", "multi_gpu", "nvidia"]


def _states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def gates(obs):
    s = _states(obs)
    return [
        ("every state imported its own checkout", all(v.get("module_file") for v in s.values()),
         ", ".join(f"{n}={v.get('module_file')}" for n, v in s.items())),
        ("torch is a ROCm build with a GPU", all(v.get("torch_hip") and v.get("cuda_available") for v in s.values()),
         ", ".join(f"{n}: hip={v.get('torch_hip')} gpus={v.get('device_count')}" for n, v in s.items())),
        ("KFD topology readable", all(isinstance(v.get("kfd"), dict) and "error" not in v["kfd"] for v in s.values()), ""),
    ]


def table(obs):
    rows = ["| state | link probe (active, link, source) | gate, real host | gate, card as discrete | UMA | KFD nodes |",
            "|---|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        link = v.get("gpu_link") or [v.get("nvlink_active"), "NVLink", "NVML (no _gpu_link)"]
        rows.append(f"| {n} | {link} | {v.get('discrete_why_real') or 'allowed'} | "
                    f"{v.get('discrete_why_as_discrete_card') or 'allowed'} | {v.get('uma')} | {v.get('kfd')} |")
    return "\n".join(rows)


def _link_answers(v):
    link = v.get("gpu_link")
    return bool(link) and link[2] == "KFD's topology" and link[0] in (True, False)


def base_shows_defect(base):
    return (base.get("discrete_why_as_discrete_card") or "").find("NVIDIA") >= 0 and not _link_answers(base)


def head_is_fixed(head):
    uma_ok = (not head.get("uma")) or "unified memory" in (head.get("discrete_why_real") or "")
    return head.get("discrete_why_as_discrete_card") is None and _link_answers(head) and uma_ok
