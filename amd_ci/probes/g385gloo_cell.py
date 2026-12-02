#!/usr/bin/env python3
"""One rank of a 2-rank gloo cell (G385, Windows ROCm FSDP2 over gloo). Observes only; writes JSON to --out.

Modes:
  raw_allreduce / raw_allgather / raw_reduce_scatter  torch.distributed gloo collective on --device tensors
  fsdp      torch fully_shard on a tiny nn.Linear stack, one fwd / bwd / step, on --device
  unsloth   unsloth native FSDP2 shard_model (fsdp2_native.py loaded by path from --checkout, like the gloo
            tests do), one fwd / bwd / step; the device is whatever unsloth picks (cuda:0 on a GPU host
            unless ACCELERATE_USE_CPU=1)
Both ranks use cuda:0 (one card). Stages are written as they pass, so a native crash leaves the last stage.
"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import os
import sys
import time
import traceback
import types
from pathlib import Path


def _load_native(checkout):
    pkg = types.ModuleType("unsloth")
    pkg.__path__ = [os.path.join(checkout, "unsloth")]
    models = types.ModuleType("unsloth.models")
    models.__path__ = [os.path.join(checkout, "unsloth", "models")]
    sys.modules.setdefault("unsloth", pkg)
    sys.modules.setdefault("unsloth.models", models)
    for name, path in (
        ("unsloth.fsdp2_launch", os.path.join(checkout, "unsloth", "fsdp2_launch.py")),
        ("unsloth.models.fsdp2_native", os.path.join(checkout, "unsloth", "models", "fsdp2_native.py")),
    ):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules["unsloth.models.fsdp2_native"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required = True)
    ap.add_argument("--device", default = "cuda")
    ap.add_argument("--rank", type = int, required = True)
    ap.add_argument("--world", type = int, default = 2)
    ap.add_argument("--port", type = int, required = True)
    ap.add_argument("--checkout", default = None)
    ap.add_argument("--out", required = True, type = Path)
    a = ap.parse_args()
    rec = {"mode": a.mode, "device_arg": a.device, "rank": a.rank, "stages": []}

    def stage(s, **kw):
        rec["stages"].append(s)
        rec.update(kw)
        a.out.write_text(json.dumps(rec, indent = 2, default = str), encoding = "utf-8")
        print(f"[rank {a.rank}] stage {s}", flush = True)

    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(a.port), RANK = str(a.rank),
                      WORLD_SIZE = str(a.world), LOCAL_RANK = str(a.rank), LOCAL_WORLD_SIZE = str(a.world))
    try:
        import torch
        import torch.distributed as dist

        stage("imported", torch = torch.__version__, hip = getattr(torch.version, "hip", None),
              cuda_available = torch.cuda.is_available(),
              device_count = torch.cuda.device_count() if torch.cuda.is_available() else 0,
              device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              nccl_available = dist.is_nccl_available(), gloo_available = dist.is_gloo_available(),
              platform = sys.platform)
        dist.init_process_group("gloo", rank = a.rank, world_size = a.world,
                                timeout = datetime.timedelta(seconds = 120))
        stage("init_done", backend = str(dist.get_backend()))
        dev = torch.device("cuda", 0) if a.device == "cuda" else torch.device("cpu")
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        if a.mode == "raw_allreduce":
            t = torch.full((8,), float(a.rank + 1), device = dev)
            stage("before_collective", tensor_device = str(t.device))
            dist.all_reduce(t)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            stage("collective_done", result = t.cpu().tolist()[:2], expected = 3.0, ok = bool((t.cpu() == 3.0).all()))
        elif a.mode == "raw_allgather":
            t = torch.full((4,), float(a.rank + 1), device = dev)
            out = torch.empty(8, device = dev)
            stage("before_collective", tensor_device = str(t.device))
            dist.all_gather_into_tensor(out, t)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            got = out.cpu().tolist()
            stage("collective_done", result = got, ok = got == [1.0] * 4 + [2.0] * 4)
        elif a.mode == "raw_reduce_scatter":
            t = torch.arange(8, dtype = torch.float32, device = dev) + a.rank
            out = torch.empty(4, device = dev)
            stage("before_collective", tensor_device = str(t.device))
            dist.reduce_scatter_tensor(out, t)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            got = out.cpu().tolist()
            base = list(range(4 * a.rank, 4 * a.rank + 4))
            stage("collective_done", result = got, ok = got == [2.0 * x + 1.0 for x in base])
        elif a.mode in ("fsdp", "unsloth"):
            import torch.nn as nn

            torch.manual_seed(0)

            class Tiny(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.layers = nn.ModuleList([nn.Linear(16, 16) for _ in range(2)])

                def forward(self, x):
                    for layer in self.layers:
                        x = torch.relu(layer(x))
                    return x

            model = Tiny()
            if a.mode == "fsdp":
                try:
                    from torch.distributed.fsdp import fully_shard
                except ImportError:
                    from torch.distributed._composable.fsdp import fully_shard
                from torch.distributed.device_mesh import init_device_mesh

                model = model.to(dev)
                mesh = init_device_mesh(dev.type, (a.world,))
                for layer in model.layers:
                    fully_shard(layer, mesh = mesh)
                fully_shard(model, mesh = mesh)
                stage("sharded", param_device = str(next(model.parameters()).device))
            else:
                native = _load_native(a.checkout)
                stage("native_loaded", native_file = native.__file__)
                try:
                    model = native.shard_model(model, native.FSDP2Config())
                except RuntimeError as e:
                    stage("refused", refused = True, refusal = str(e)[:1200])
                    dist.destroy_process_group()
                    stage("exit_clean")
                    return 0
                p = next(model.parameters())
                dev = getattr(p, "device", dev)
                stage("sharded", param_device = str(dev))
            opt = torch.optim.SGD(model.parameters(), lr = 0.1)
            x = torch.randn(4, 16, device = dev)
            loss = model(x).float().pow(2).mean()
            stage("forward_done", loss = float(loss.detach().cpu()))
            loss.backward()
            stage("backward_done")
            opt.step()
            if str(dev).startswith("cuda"):
                torch.cuda.synchronize()
            stage("step_done", ok = True)
        else:
            raise SystemExit(f"unknown mode {a.mode}")
        dist.barrier()
        dist.destroy_process_group()
        stage("exit_clean")
        return 0
    except BaseException as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"[:1500]
        rec["traceback"] = traceback.format_exc()[-3000:]
        a.out.write_text(json.dumps(rec, indent = 2, default = str), encoding = "utf-8")
        return 2


if __name__ == "__main__":
    sys.exit(main())
