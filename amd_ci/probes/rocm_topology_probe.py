#!/usr/bin/env python3
"""Probe: what UNSLOTH_PARALLEL=auto's block swap gate and GPU link probe answer on this ROCm host, plus the raw
KFD topology they should read. Runs in a child so the checkout's unsloth is the one imported."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_CHILD = r'''
import json, os, sys
sys.path.insert(0, sys.argv[1])
out = {}
root = "/sys/class/kfd/kfd/topology/nodes"
raw = {}
try:
    for n in sorted(os.listdir(root)):
        if not n.isdigit():
            continue
        entry = {}
        try:
            for line in open(os.path.join(root, n, "properties")):
                k, _, v = line.partition(" ")
                if k in ("simd_count", "cpu_cores_count"):
                    entry[k] = int(v)
        except OSError as exc:
            entry["error"] = type(exc).__name__
        links = []
        for kind in ("io_links", "p2p_links"):
            d = os.path.join(root, n, kind)
            if os.path.isdir(d):
                for l in os.listdir(d):
                    try:
                        p = dict(line.split() for line in open(os.path.join(d, l, "properties")) if len(line.split()) == 2)
                        links.append([kind, int(p.get("type", -1)), int(p.get("node_to", -1))])
                    except OSError as exc:
                        links.append([kind, type(exc).__name__])
        entry["links"] = links
        raw[n] = entry
except OSError as exc:
    raw = {"error": type(exc).__name__}
out["kfd"] = raw
import torch
out["torch_hip"] = getattr(torch.version, "hip", None)
out["cuda_available"] = torch.cuda.is_available()
out["device_count"] = torch.cuda.device_count()
import unsloth.parallel_auto as auto
out["module_file"] = auto.__file__
out["nvlink_active"] = auto._nvlink_active()
out["has_gpu_link"] = hasattr(auto, "_gpu_link")
out["gpu_link"] = list(auto._gpu_link()) if hasattr(auto, "_gpu_link") else None
out["xgmi_active"] = auto._xgmi_active() if hasattr(auto, "_xgmi_active") else "missing"
out["discrete_why_real"] = auto._discrete_cuda_why()
import unsloth.models._uma_safetensors as uma
out["uma"] = uma.is_integrated_unified_memory_gpu()
uma.is_integrated_unified_memory_gpu = lambda: False
out["discrete_why_as_discrete_card"] = auto._discrete_cuda_why()
print("PROBE_JSON " + json.dumps(out, default=str))
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    a, _ = ap.parse_known_args()
    p = subprocess.run(
        [sys.executable, "-c", _CHILD, str(a.checkout.resolve())],
        capture_output = True, text = True, timeout = 900,
        env = {**__import__("os").environ, "UNSLOTH_IS_PRESENT": "1"},
    )
    obs = {"rc": p.returncode, "stderr_tail": p.stderr[-3000:]}
    for line in p.stdout.splitlines():
        if line.startswith("PROBE_JSON "):
            obs.update(json.loads(line[len("PROBE_JSON "):]))
    a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
