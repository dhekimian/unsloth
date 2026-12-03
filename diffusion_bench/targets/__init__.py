# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Target adapters: where a plan's cells run. One module per target kind, each with

  prepare(plan, out_dir, **opts) -> dict   launch artifacts (notebooks, workflows, bundle, launch script), offline
  collect(run_dir) -> list[dict]           the records a finished run left (record.json per cell), tagged with the
                                           plan's target / arm when the record lacks them

Target names: "colab:T4|T4-HM|L4|A100-40|A100-80|G4", "kaggle:T4x2", "local:B200", "amd:gfx1151-linux|gfx1151-windows",
"mac:macos-15", "cpu" (Colab CPU High-RAM via cloud_pool --cpu), "tester:<label>" (export_tester_bundle.py).
"""

from __future__ import annotations

import importlib

# Per-target facts the scheduler needs. vram_gb / dtypes / cu_per_h follow cloud_pool.TIERS (2026-11); timing says
# whether a timed arm may run there at all (local GPUs are shared: correctness only); max_vm_min caps one VM's
# planned work below the launcher's wall timeout (colab 22000 s, kaggle 42500 s, GitHub jobs 330 / 600 min).
# disk_gb: free disk after setup (Colab VMs: a 236 GB root, ~16 GB used by the two stacks' venvs); unknown = None.
TARGETS: dict = {
    "colab:T4": {"kind": "colab", "gpu": "T4", "vram_gb": 15.0, "ram_gb": 12.7, "dtypes": ["fp16", "fp32"],
                 "cc": "7.5", "cu_per_h": 1.07, "lanes": 1, "timing": True, "max_vm_min": 330, "setup_min": 25, "disk_gb": 220.0},
    # the same T4 card on Colab's high-RAM shape (`--gpu T4-HM` = `colab new --gpu T4 --high-mem`; cloud_pool.TIERS
    # "T4-HM": 51 GB host, 8 vCPUs): the T4 target for formats whose host-RAM hint the 12.7 GB VM cannot hold
    # (Qwen-Image-2.1 INT8 / GGUF, Z-Image-Turbo dense); est / card keys stay "T4" (plan.EST_KEY)
    "colab:T4-HM": {"kind": "colab", "gpu": "T4-HM", "vram_gb": 15.0, "ram_gb": 51.0, "dtypes": ["fp16", "fp32"],
                    "cc": "7.5", "cu_per_h": 1.27, "lanes": 1, "timing": True, "max_vm_min": 330, "setup_min": 25,
                    "disk_gb": 220.0},
    "colab:L4": {"kind": "colab", "gpu": "L4", "vram_gb": 22.5, "ram_gb": 53.0,
                 "dtypes": ["fp16", "bf16", "fp8", "fp32"], "cc": "8.9", "cu_per_h": 1.54, "lanes": 1,
                 "timing": True, "max_vm_min": 330, "setup_min": 20, "disk_gb": 220.0},
    "colab:A100-40": {"kind": "colab", "gpu": "A100", "vram_gb": 40.0, "ram_gb": 83.5,
                      "dtypes": ["fp16", "bf16", "fp32"], "cc": "8.0", "cu_per_h": 5.3, "lanes": 1, "timing": True,
                      "max_vm_min": 330, "setup_min": 15, "disk_gb": 220.0},
    "colab:A100-80": {"kind": "colab", "gpu": "A100-HM", "vram_gb": 80.0, "ram_gb": 167.0,
                      "dtypes": ["fp16", "bf16", "fp32"], "cc": "8.0", "cu_per_h": 6.77, "lanes": 1, "timing": True,
                      "max_vm_min": 330, "setup_min": 15, "disk_gb": 220.0},
    "colab:G4": {"kind": "colab", "gpu": "G4", "vram_gb": 95.6, "ram_gb": 176.9,
                 "dtypes": ["fp16", "bf16", "fp8", "nvfp4", "fp32"], "cc": "12.0", "cu_per_h": 8.9, "lanes": 1,
                 "timing": True, "max_vm_min": 330, "setup_min": 12, "disk_gb": 220.0},
    # write_cap_gb: Kaggle's /tmp turned read-only after about 90-100 GB WRITTEN in one kernel (val_nov21; freeing
    # files does not give it back), so the planner packs a Kaggle VM's comparisons under it (cards' min_disk_gib)
    "kaggle:T4x2": {"kind": "kaggle", "gpu": "T4x2", "vram_gb": 15.0, "ram_gb": 29.0, "dtypes": ["fp16", "fp32"],
                    "cc": "7.5", "cu_per_h": 0.0, "lanes": 2, "timing": True, "max_vm_min": 690, "setup_min": 30,
                    "write_cap_gb": 90.0},
    "local:B200": {"kind": "local", "gpu": "B200", "vram_gb": 180.0, "ram_gb": 1000.0,
                   "dtypes": ["fp16", "bf16", "fp8", "nvfp4", "fp32"], "cc": "10.0", "cu_per_h": 0.0, "lanes": 1,
                   "timing": False, "max_vm_min": 100000, "setup_min": 0},
    "amd:gfx1151-linux": {"kind": "amd", "gpu": "gfx1151", "vram_gb": 62.5, "ram_gb": 62.5,
                          "dtypes": ["fp16", "bf16", "fp32"], "cc": None, "cu_per_h": 0.0, "lanes": 1,
                          "timing": True, "max_vm_min": 540, "setup_min": 60, "os": "linux"},
    "amd:gfx1151-windows": {"kind": "amd", "gpu": "gfx1151", "vram_gb": 62.5, "ram_gb": 62.5,
                            "dtypes": ["fp16", "bf16", "fp32"], "cc": None, "cu_per_h": 0.0, "lanes": 1,
                            "timing": True, "max_vm_min": 540, "setup_min": 60, "os": "windows"},
    "mac:macos-15": {"kind": "mac", "gpu": "MPS", "vram_gb": 7.0, "ram_gb": 7.0, "dtypes": ["fp16", "bf16", "fp32"],
                     "cc": None, "cu_per_h": 0.0, "lanes": 1, "timing": True, "max_vm_min": 300, "setup_min": 20},
    "cpu": {"kind": "cpu", "gpu": "CPU", "vram_gb": 0.0, "ram_gb": 51.0, "dtypes": ["fp32", "bf16", "fp16"],
            "cc": None, "cu_per_h": 0.26, "lanes": 1, "timing": True, "max_vm_min": 600, "setup_min": 20},
}
KINDS = ("colab", "kaggle", "local", "amd", "mac", "cpu", "tester")


# An outside tester's card label -> NVIDIA compute capability (first match, case-insensitive, "-" / "_" as spaces)
TESTER_CC = (("rtx pro 6000", "12.0"), ("5090", "12.0"), ("5080", "12.0"), ("b200", "10.0"), ("gb200", "10.0"),
             ("h100", "9.0"), ("h200", "9.0"), ("4090", "8.9"), ("4080", "8.9"), ("6000 ada", "8.9"), ("ada", "8.9"),
             ("l40", "8.9"), ("l4", "8.9"), ("a100", "8.0"), ("3090", "8.6"), ("3080", "8.6"), ("a10", "8.6"),
             ("a6000", "8.6"), ("t4", "7.5"))


def dtypes_for_cc(cc) -> list:
    """The formats a capability can compute: bf16 from sm80, fp8 from sm89, nvfp4 from sm100 (sm120 included).
    Unknown (None): every format, the cell's own min_compute_cap gate decides on the tester's card at run time."""
    if cc in (None, ""):
        return ["fp16", "bf16", "fp8", "nvfp4", "fp32"]
    v = tuple(int(x) for x in str(cc).split(".")[:2])
    return ["fp16", "fp32"] + (["bf16"] if v >= (8, 0) else []) + (["fp8"] if v >= (8, 9) else []) + \
        (["nvfp4"] if v >= (10, 0) else [])


def tester_cc(label: str):
    low = " " + str(label).lower().replace("-", " ").replace("_", " ") + " "
    for key, cc in TESTER_CC:
        if key in low:
            return cc
    return None


def target_info(name: str) -> dict:
    if name in TARGETS:
        return {"name": name, **TARGETS[name]}
    if name.startswith("tester:"):
        # the tester's own GPU decides (an RTX 5090 runs NVFP4): its capability from the label, or a request's
        # {"name": "tester:<label>", "cc": "12.0"} (plan.norm_target recomputes the dtypes), else runtime-gated
        label = name.split(":", 1)[1]
        cc = tester_cc(label)
        return {"name": name, "kind": "tester", "gpu": label, "vram_gb": None, "ram_gb": None,
                "dtypes": dtypes_for_cc(cc), "cc": cc, "cu_per_h": 0.0, "lanes": 1, "timing": True,
                "max_vm_min": 100000, "setup_min": 0}
    raise KeyError(f"unknown target {name!r}; known: {sorted(TARGETS)} or tester:<label>")


def slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in name.lower()).strip("-")


def adapter(kind_or_name: str):
    """The adapter module for a target kind ("colab") or name ("colab:L4")."""
    kind = kind_or_name.split(":", 1)[0]
    if kind not in KINDS or kind == "tester":
        raise KeyError(f"no adapter for {kind_or_name!r} (tester: use export_tester_bundle.py)")
    return importlib.import_module(f"{__name__}.{kind}")
