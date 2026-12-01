#!/usr/bin/env python3
"""The auto planner's ROCm topology read and block swap gate on this host, at one state. argv: OUT. Observes only."""
import json, os, sys

res = {}
try:
    import torch
    res["hip"] = torch.version.hip
    res["device_count"] = torch.cuda.device_count()
    res["is_integrated"] = [bool(getattr(torch.cuda.get_device_properties(i), "is_integrated", 0))
                            for i in range(torch.cuda.device_count())]
    from unsloth import parallel_auto as auto
    res["nvlink_active"] = auto._nvlink_active()
    res["has_xgmi_probe"] = hasattr(auto, "_xgmi_active")
    if res["has_xgmi_probe"]:
        res["xgmi_active"] = auto._xgmi_active()
        res["gpu_link"] = list(auto._gpu_link())
    # The real gate, as this APU really is and as on a discrete ROCm card (UNSLOTH_FORCE_UMA=0). The UMA check
    # is lru_cached per process: clear it between the two reads.
    from unsloth.models import _uma_safetensors as uma
    os.environ.pop("UNSLOTH_FORCE_UMA", None)
    uma.is_integrated_unified_memory_gpu.cache_clear()
    res["uma_real"] = uma.is_integrated_unified_memory_gpu()
    res["discrete_why_real"] = auto._discrete_cuda_why()
    os.environ["UNSLOTH_FORCE_UMA"] = "0"
    uma.is_integrated_unified_memory_gpu.cache_clear()
    res["discrete_why_forced_discrete"] = auto._discrete_cuda_why()
    os.environ.pop("UNSLOTH_FORCE_UMA")
    uma.is_integrated_unified_memory_gpu.cache_clear()
    # KFD's topology as the probe reads it.
    root = "/sys/class/kfd/kfd/topology/nodes"
    topo = {}
    for node in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        entry = {}
        try:
            entry["props"] = {k: v for k, v in (l.split() for l in open(f"{root}/{node}/properties") if len(l.split()) == 2)
                              if k in ("simd_count", "cpu_cores_count", "gfx_target_version", "p2p_links_count",
                                       "io_links_count", "location_id", "domain")}
            for kind in ("io_links", "p2p_links"):
                d = f"{root}/{node}/{kind}"
                if os.path.isdir(d):
                    entry[kind] = [{k: v for k, v in (l.split() for l in open(f"{d}/{x}/properties") if len(l.split()) == 2)
                                    if k in ("type", "node_from", "node_to", "weight")} for x in sorted(os.listdir(d))]
        except Exception as e:  # noqa: BLE001
            entry["error"] = repr(e)
        topo[node] = entry
    res["kfd_topology"] = topo
except Exception as e:  # noqa: BLE001
    import traceback
    res["error"] = f"{type(e).__name__}: {e}"
    res["traceback"] = traceback.format_exc()[-3000:]
open(sys.argv[1], "w", encoding = "utf-8").write(json.dumps(res, indent = 2, default = str))
