import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch


def observe(checkout):
    sys.path.insert(0, str(checkout / "studio" / "backend"))
    import torch
    from core.inference import gpu_arbiter as arb, gpu_residency as residency
    from core.inference.diffusion_memory import _cuda_memory_reading
    from core.inference.llama_cpp import LlamaCppBackend
    from utils.hardware import get_visible_gpu_utilization

    util = get_visible_gpu_utilization()
    apus = sorted(LlamaCppBackend._rocm_unified_memory_gpu_ids())
    props = torch.cuda.get_device_properties(0)
    observation = {
        "architecture": props.gcnArchName.split(":")[0],
        "hip_reading": _cuda_memory_reading("rocm"),
        "telemetry": util,
        "apus": apus,
        "ram_mib": LlamaCppBackend._available_system_memory_mib(),
        "pool": residency._free_mib_by_gpu(),
        "cases": {},
    }
    if not apus:
        return observation
    gpu = apus[0]
    slot = {"kind": "chat", "model": "synthetic-resident-chat"}
    for label, weights, headroom, kind, owner in (
        ("fits", 77 * 1024, 8 * 1024, "image", arb.DIFFUSION),
        ("small", 5 * 1024, 3 * 1024, "image", arb.DIFFUSION),
        ("reserve", 96 * 1024, 1024, "image", arb.DIFFUSION),
        ("oversized", 1048576, 3072, "image", arb.DIFFUSION),
        ("video_reserve", 96 * 1024, 1024, "video", arb.VIDEO),
    ):
        need = residency.MediaNeed({gpu: weights + headroom}, weights_mib=weights,
                                   headroom_mib=headroom, kind=kind)
        fit, budget = residency.can_load_alongside(owner, need)
        for policy in ("fit", "always"):
            evicted = []
            with (
                patch.object(arb, "_residents", {arb.CHAT: frozenset({gpu})}),
                patch.object(arb, "_owner", arb.CHAT),
                patch.object(arb, "_accounts", {}),
                patch.object(arb, "_media_needs", {}),
                patch.object(arb, "resident_slots", return_value=[slot]),
                patch.dict(arb._EVICTORS, {arb.CHAT: lambda: None}),
                patch.object(residency, "chat_load_in_flight", return_value=False),
                patch.object(residency, "foreign_on", return_value=0),
            ):
                try:
                    arb.acquire_for(owner, policy=policy, need_mib=need, evicted=evicted)
                    refusal = None
                except arb.MultiModelAlwaysRefusal as exc:
                    refusal = str(exc)
                observation["cases"][f"{label}_{policy}"] = {
                    "fit": fit, "budget": budget, "refusal": refusal,
                    "chat_kept": arb.CHAT in arb._view(), "evicted": evicted,
                }
    return observation


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", required=True)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(observe(args.checkout), indent=2), encoding="utf-8")
