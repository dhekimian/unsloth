#!/usr/bin/env python3
"""Probe for unsloth #21130: the ROCm skinny decode linear at LoRA ranks 16 / 32 / 64 / 128 on Qwen3-0.6B shapes.
Per state: which reduce variant each rank launches, error vs an fp64 reference (state arm, forced-reduce arm,
plain torch), and HIP-graph decode-step time of the state arm vs the forced-reduce arm, ABBA interleaved in one
process. Also runs tests/test_rocm_skinny_linear.py. Observes only."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

SHAPES = {"q": (2048, 1024), "k": (1024, 1024), "v": (1024, 1024), "o": (1024, 2048),
          "gate": (3072, 1024), "up": (3072, 1024), "down": (1024, 3072)}
LAYERS = 28
RANKS = (16, 32, 64, 128)
ROWS = (1, 4, 8)
SCALE = 2.0


def load(checkout):
    os.environ["UNSLOTH_ROCM_SKINNY_LINEAR"] = "1"
    os.environ["UNSLOTH_ROCM_SKINNY_LINEAR_CONFIG"] = ""
    path = Path(checkout) / "unsloth" / "kernels" / "rocm_skinny_linear.py"
    spec = importlib.util.spec_from_file_location("_rsl_probe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Recorder:
    def __init__(self, kernel, log):
        self.kernel, self.log = kernel, log

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def run(*a, **k):
            self.log.append(bool(k.get("LORA_IN_REDUCE")))
            return launch(*a, **k)
        return run


def run_arm(mod, arm, X, W, A, B):
    """arm 'state' = the checkout as is; 'reduce' = LoRA term in the reduce kernel at every rank."""
    old = mod._HIP
    if arm == "reduce":
        mod._HIP = False
    try:
        return mod._launch(X, W, A, B, SCALE, None, mod.pick_config(W.shape[0], W.shape[1]))
    finally:
        mod._HIP = old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    obs = {"state": args.state}
    try:
        import torch
        obs["torch"] = torch.__version__
        obs["torch_hip"] = getattr(torch.version, "hip", None)
        obs["gpu"] = torch.cuda.get_device_properties(0).gcnArchName if torch.cuda.is_available() else None
        mod = load(args.checkout)
        obs["module_hip"] = bool(mod._HIP)
        obs["triton"] = getattr(mod.triton, "__version__", None) if mod.triton else None
        dev = "cuda"
        g = torch.Generator(device = dev).manual_seed(3407)
        dt = torch.bfloat16

        def rn(*s, std = 1.0):
            return (torch.randn(*s, generator = g, device = dev, dtype = torch.float32) * std).to(dt)

        # Engagement: which reduce variant each rank takes (state arm).
        log = []
        mod._splitk_reduce_kernel = Recorder(mod._splitk_reduce_kernel, log)
        engaged = {}
        for R in RANKS:
            log.clear()
            N, K = SHAPES["down"]
            run_arm(mod, "state", rn(4, K), rn(N, K, std = 0.02), rn(R, K, std = K ** -0.5), rn(N, R, std = 0.02))
            torch.cuda.synchronize()
            engaged[R] = log[:]
        obs["lora_in_reduce"] = {str(R): v for R, v in engaged.items()}

        # Accuracy vs fp64, one layer, normal and outlier activations.
        acc = []
        for R in RANKS:
            for M in (1, 8):
                for kind in ("normal", "outlier"):
                    for name, (N, K) in SHAPES.items():
                        X = rn(M, K)
                        if kind == "outlier":
                            X[:, :: max(1, K // 8)] = 300.0
                        W, A, B = rn(N, K, std = 0.02), rn(R, K, std = K ** -0.5), rn(N, R, std = 0.02)
                        ref = X.double() @ W.double().T + SCALE * (X.double() @ A.double().T) @ B.double().T
                        row = {"R": R, "M": M, "kind": kind, "proj": name}
                        for arm in ("state", "reduce"):
                            y = run_arm(mod, arm, X, W, A, B)
                            row[arm] = (y.double() - ref).abs().max().item()
                        y = X @ W.T + SCALE * ((X @ A.T) @ B.T)
                        row["torch"] = (y.double() - ref).abs().max().item()
                        row["finite"] = bool(torch.isfinite(run_arm(mod, "state", X, W, A, B)).all())
                        acc.append(row)
        obs["accuracy"] = acc

        # Timing: one HIP graph per (rank, rows, arm) over 28 layers x 7 projections, ABBA x3.
        weights = [{n: rn(N, K, std = 0.02) for n, (N, K) in SHAPES.items()} for _ in range(LAYERS)]
        timing = {}
        for R in RANKS:
            adapters = [{n: (rn(R, K, std = K ** -0.5), rn(N, R, std = 0.02)) for n, (N, K) in SHAPES.items()}
                        for _ in range(LAYERS)]
            for M in ROWS:
                xs = {K: rn(M, K) for K in {k for _, k in SHAPES.values()}}
                graphs = {}
                for arm in ("state", "reduce"):
                    def step():
                        for li in range(LAYERS):
                            for n, (N, K) in SHAPES.items():
                                a, b = adapters[li][n]
                                run_arm(mod, arm, xs[K], weights[li][n], a, b)
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        for _ in range(3):
                            step()
                    torch.cuda.current_stream().wait_stream(s)
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr):
                        step()
                    graphs[arm] = gr
                for gr in graphs.values():
                    for _ in range(10):
                        gr.replay()
                torch.cuda.synchronize()
                res = {"state": [], "reduce": []}
                for arm in ("state", "reduce", "reduce", "state") * 3:
                    e0, e1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                    e0.record()
                    for _ in range(30):
                        graphs[arm].replay()
                    e1.record()
                    torch.cuda.synchronize()
                    res[arm].append(e0.elapsed_time(e1) / 30)
                timing[f"r{R}_m{M}"] = res
                del graphs
        obs["timing_ms"] = timing
    except Exception as e:
        obs["error"] = f"{type(e).__name__}: {e}"
        obs["traceback"] = traceback.format_exc()[-3000:]

    # The kernel test file at this state, on the real GPU.
    try:
        junit = args.out.resolve().with_suffix(".junit.xml")
        t0 = time.time()
        p = subprocess.run([sys.executable, "-m", "pytest", "tests/test_rocm_skinny_linear.py", "-q",
                            "-o", "addopts=", "-p", "no:cacheprovider", f"--junitxml={junit}"],
                           cwd = args.checkout, capture_output = True, text = True, timeout = 1800)
        obs["pytest_rc"] = p.returncode
        obs["pytest_s"] = round(time.time() - t0, 1)
        obs["pytest_tail"] = p.stdout[-1500:] + p.stderr[-800:]
        failed = []
        if junit.exists():
            import xml.etree.ElementTree as ET
            for tc in ET.parse(junit).getroot().iter("testcase"):
                if tc.find("failure") is not None or tc.find("error") is not None:
                    failed.append(tc.get("classname", "") + "::" + tc.get("name", ""))
                obs.setdefault("pytest_counts", {"total": 0, "skipped": 0})
                obs["pytest_counts"]["total"] += 1
                if tc.find("skipped") is not None:
                    obs["pytest_counts"]["skipped"] += 1
        obs["pytest_failed"] = failed
    except Exception as e:
        obs["pytest_error"] = f"{type(e).__name__}: {e}"
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
