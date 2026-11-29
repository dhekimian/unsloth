#!/usr/bin/env python3
"""(r14b Windows copy: adds --cases, a subset of the cases.)
Probe (PR 20269): MiniMax-H3's Qwen3-VL vision patch embed (Conv3d 3 -> 1152, kernel = stride = (2, 16, 16), fp32
as H3 runs that tower) on the real card, through this checkout's own ``install_patch_embed_linear``.

Observes only (judged by criteria/h3_patch_embed_timing.py). Route facts come from the checkout's ``video.py`` AST:
whether ``VideoBackend._load_h3_modular_pipeline`` calls ``install_patch_embed_linear`` and on which line relative to
placement (``enable_auto_cpu_offload`` / ``pipe.to``). Each case runs in its own subprocess with a fresh, empty
MIOpen user db + kernel cache (MIOPEN_USER_DB_PATH, MIOPEN_CUSTOM_CACHE_DIR), so every first call is cold:

  modular            the modular loader's own sequence: installer only when the loader calls it, then placement
  install_then_leaf  the same, then diffusers leaf-level group offload on the encoder (H3's TE stream / sync mode)
  leaf_then_install  diffusers leaf-level group offload first, then the installer (the hook-owned forward branch)
  accel_then_install accelerate AlignDevicesHook on proj first, then the installer
  stock              no installer at all: the cold MIOpen Conv3d control (same code in every state)

Per case and patch count: matmul engagement count, stock conv3d count, first-call seconds, steady median ms, max abs
diff vs a CPU fp32 F.conv3d reference, any exception; the parent records a child crash (signal) or timeout."""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CASES = ("modular", "install_then_leaf", "leaf_then_install", "accel_then_install", "stock")
ROUTE_GATED = ("modular", "install_then_leaf")


def route_facts(checkout: Path) -> dict:
    path = checkout / "studio" / "backend" / "core" / "inference" / "video.py"
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_load_h3_modular_pipeline":
            fn = node
            break
    out = {"video_py": str(path), "loader_found": fn is not None, "install_lines": [], "offload_lines": [],
           "pipe_to_lines": []}
    if fn is None:
        return out
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
        if name == "install_patch_embed_linear":
            out["install_lines"].append(node.lineno)
        elif name == "enable_auto_cpu_offload":
            out["offload_lines"].append(node.lineno)
        elif name == "to" and isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "pipe":
            out["pipe_to_lines"].append(node.lineno)
    first_place = min(out["offload_lines"] + out["pipe_to_lines"], default = None)
    out["calls_installer"] = bool(out["install_lines"])
    out["installer_before_placement"] = bool(out["install_lines"]) and first_place is not None and min(
        out["install_lines"]) < first_place
    return out


CHILD = r'''
import json, os, statistics, sys, time, traceback, types
backend, case, sizes, route_install, out_path = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), sys.argv[4] == "1", sys.argv[5]
sys.path.insert(0, backend)
res = {"case": case, "sizes": {}}
def dump():
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=str)
try:
    import torch
    import torch.nn.functional as F
    import core.inference.diffusion_patch_embed as P
    res.update(file=P.__file__, torch=torch.__version__, hip=getattr(torch.version, "hip", None),
               cuda_available=torch.cuda.is_available(),
               arch=getattr(torch.cuda.get_device_properties(0), "gcnArchName", None) if torch.cuda.is_available() else None,
               has_hook_branch=hasattr(P, "_hook_wraps_conv3d_forward"),
               miopen_db=os.environ.get("MIOPEN_USER_DB_PATH"), cudnn_enabled=torch.backends.cudnn.enabled)
    try:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed as PE
        res["patch_embed_class"] = "transformers." + PE.__name__
    except Exception as exc:
        res["patch_embed_import_error"] = repr(exc)
        class Qwen3VLVisionPatchEmbed(torch.nn.Module):
            def __init__(self, config):
                super().__init__()
                self.patch_size, self.temporal_patch_size = config.patch_size, config.temporal_patch_size
                self.in_channels, self.embed_dim = config.in_channels, config.hidden_size
                k = [self.temporal_patch_size, self.patch_size, self.patch_size]
                self.proj = torch.nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=k, stride=k, bias=True)
            def forward(self, h):
                h = h.view(-1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size)
                return self.proj(h.to(dtype=self.proj.weight.dtype)).view(-1, self.embed_dim)
        PE = Qwen3VLVisionPatchEmbed
        res["patch_embed_class"] = "local_copy." + PE.__name__
    # H3 conditioner vision_config (Qwen3-VL-32B): in_channels 3, hidden 1152, patch 16, temporal 2.
    cfg = types.SimpleNamespace(patch_size=16, temporal_patch_size=2, in_channels=3, hidden_size=1152)
    torch.manual_seed(0)
    te = torch.nn.Module(); te.model = torch.nn.Module(); te.model.visual = torch.nn.Module()
    te.model.visual.patch_embed = PE(cfg).float()
    pe = te.model.visual.patch_embed
    proj = pe.proj
    w_cpu, b_cpu = proj.weight.detach().clone(), proj.bias.detach().clone()
    pipe = types.SimpleNamespace(components={"text_encoder": te})
    target = types.SimpleNamespace(device="cuda", dtype=torch.float32)
    counts = {"linear": 0, "conv3d": 0}
    _lin, _conv = P.patch_conv_as_linear, F.conv3d
    def lin(*a, **k):
        counts["linear"] += 1
        return _lin(*a, **k)
    def conv(*a, **k):
        counts["conv3d"] += 1
        return _conv(*a, **k)
    P.patch_conv_as_linear = lin
    torch.nn.functional.conv3d = conv
    installed = None
    def install():
        return P.install_patch_embed_linear(pipe, target, rocm_only=True)
    def leaf():
        from diffusers.hooks import apply_group_offloading
        apply_group_offloading(te.model, onload_device=torch.device("cuda"), offload_device=torch.device("cpu"),
                               offload_type="leaf_level", use_stream=False)
    if case == "modular":
        installed = install() if route_install else None
        te.to("cuda")
    elif case == "install_then_leaf":
        installed = install() if route_install else None
        leaf()
    elif case == "leaf_then_install":
        leaf()
        res["hooked_before_install"] = "forward" in proj.__dict__
        installed = install()
    elif case == "accel_then_install":
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module
        te.to("cuda")
        add_hook_to_module(proj, AlignDevicesHook(execution_device=torch.device("cuda", 0), io_same_device=False))
        res["hooked_before_install"] = "forward" in proj.__dict__
        installed = install()
    elif case == "stock":
        te.to("cuda")
    res["installed"] = installed
    res["route_install"] = route_install
    res["instance_forward_swapped"] = "forward" in proj.__dict__
    res["instance_conv_forward_swapped"] = "_conv_forward" in proj.__dict__
    dump()
    with torch.no_grad():
        for n in sizes:
            row = {}
            res["sizes"][str(n)] = row
            g = torch.Generator().manual_seed(n)
            x_cpu = torch.randn(n, 3 * 2 * 16 * 16, generator=g)
            ref = _conv(x_cpu.view(-1, 3, 2, 16, 16), w_cpu, b_cpu, stride=(2, 16, 16)).view(-1, 1152)
            x = x_cpu.cuda()
            torch.cuda.synchronize()
            c0 = dict(counts)
            dump()
            try:
                t0 = time.perf_counter()
                y = pe(x)
                torch.cuda.synchronize()
                row["first_s"] = time.perf_counter() - t0
                row["first_linear"] = counts["linear"] - c0["linear"]
                row["first_conv3d"] = counts["conv3d"] - c0["conv3d"]
                row["max_abs_diff"] = float((y.float().cpu() - ref).abs().max())
                row["ref_max_abs"] = float(ref.abs().max())
                dump()
                for _ in range(2):
                    pe(x)
                torch.cuda.synchronize()
                ts = []
                for _ in range(10):
                    t0 = time.perf_counter(); pe(x); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
                row["steady_ms"] = statistics.median(ts)
                row["steady_ms_spread"] = [min(ts), max(ts)]
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"[:2000]
                row["traceback"] = traceback.format_exc()[-3000:]
            dump()
    res["counts_total"] = counts
except Exception as exc:
    res["error"] = f"{type(exc).__name__}: {exc}"
    res["traceback"] = traceback.format_exc()[-4000:]
dump()
'''


def run_case(backend: str, case: str, sizes: list[int], route_install: bool, timeout: int) -> dict:
    root = Path(tempfile.mkdtemp(prefix = f"miopen_{case}_", dir = os.environ.get("RUNNER_TEMP") or None))
    db, kc = root / "userdb", root / "kcache"
    db.mkdir(); kc.mkdir()
    env = dict(os.environ)
    env.pop("UNSLOTH_PATCH_EMBED_LINEAR", None)
    env.update(MIOPEN_USER_DB_PATH = str(db), MIOPEN_CUSTOM_CACHE_DIR = str(kc))
    out = root / "res.json"
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, "-c", CHILD, backend, case, json.dumps(sizes), "1" if route_install else "0",
                            str(out)], env = env, cwd = backend, capture_output = True, text = True, timeout = timeout)
        rc, tail, timed_out = p.returncode, (p.stderr or "")[-3000:], False
    except subprocess.TimeoutExpired as exc:
        rc, tail, timed_out = None, str(exc.stderr or "")[-3000:], True
    res: dict = {}
    if out.is_file():
        try:
            res = json.loads(out.read_text(encoding = "utf-8"))
        except Exception as exc:  # noqa: BLE001
            res = {"parse_error": repr(exc)}
    res.update(rc = rc, timed_out = timed_out, wall_s = time.time() - t0, stderr_tail = tail,
               miopen_db_files_after = sorted(str(p.relative_to(root)) for p in db.rglob("*") if p.is_file())[:20])
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--sizes", default = "16384,32768")
    ap.add_argument("--timeout", type = int, default = 1500)
    ap.add_argument("--cases", default = ",".join(CASES), help = "subset of the cases, in this order")
    a = ap.parse_args()
    backend = str(a.checkout / "studio" / "backend")
    sizes = [int(s) for s in a.sizes.split(",") if s]
    obs: dict = {"state": a.state, "route": route_facts(a.checkout), "sizes": sizes, "cases": {}}
    a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    route_install = bool(obs["route"].get("calls_installer"))
    obs["cases_run"] = [c for c in a.cases.split(",") if c in CASES]
    for case in obs["cases_run"]:
        obs["cases"][case] = run_case(backend, case, sizes, route_install if case in ROUTE_GATED else True, a.timeout)
        a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
        print(f"[{a.state}] {case}: rc={obs['cases'][case].get('rc')} "
              f"{json.dumps(obs['cases'][case].get('sizes'), default = str)[:600]}", flush = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
