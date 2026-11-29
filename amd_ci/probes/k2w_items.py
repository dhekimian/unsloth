#!/usr/bin/env python3
"""Round-13 Windows gfx1151 Krea-2 items (observes only; judged by criteria/k2w_measure.py). Every arm is a fresh
process (probes/k2w/win_arm.py) rendering Krea-2-Turbo 1024^2, 8 steps, the same prompts and seeds (1 warm-up + 3 timed).

  wsmoke  device / arch / HIP, Triton import, Studio's compile-runtime answer (main tree)
  krea    arms, order A B C A B C (K2W_ORDER):
            A  main tree, speed unset (Auto), Studio defaults; 1 warm-up + 5 timed (the deferred compile engages on
               the 3rd generation, so timed 0 is the eager `off` phase and timed 1+ the compiled one)
            B  main tree, speed_mode=eager (keeps TunableOp / MIOpen db / weight pitch)
            C  B plus F.scaled_dot_product_attention fed contiguous q/k/v
            D  head tree (main + the job patch: unset speed on a no-compile ROCm load resolves eager), speed unset
            E  A with UNSLOTH_DIFFUSION_ROCM_COMPILE=0 (a load that never compiles)
            F  D with UNSLOTH_DIFFUSION_ROCM_COMPILE=0 (the patch's case)
No token is read or passed; only the public unsloth/Krea-2-Turbo repo is fetched (token=False).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from k2w_common import K2W, prefetch, run_code, run_py

KREA = "unsloth/Krea-2-Turbo"
PATTERNS = ["model_index.json", "scheduler/*", "tokenizer/*"] + [
    f"{sub}/{x}"
    for sub, stem in (("text_encoder", "model"), ("vae", "diffusion_pytorch_model"),
                      ("transformer", "diffusion_pytorch_model"))
    for x in ("config.json", f"{stem}.safetensors", f"{stem}.safetensors.index.json", f"{stem}-*-of-*.safetensors")
]
GEN = {"width": 1024, "height": 1024, "steps": 8}
ORDER = os.environ.get("K2W_ORDER", "ABEFCAFEB")

WSMOKE = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
out = {}
import torch
p = torch.cuda.get_device_properties(0)
out.update(torch = torch.__version__, hip = getattr(torch.version, "hip", None), arch = getattr(p, "gcnArchName", None),
           total_gib = round(p.total_memory / 2**30, 2), platform = sys.platform)
try:
    import triton
    out["triton"] = triton.__version__
except Exception as e:
    out["triton"] = repr(e)[:200]
try:
    from core.inference import diffusion_speed as S
    out["torch_compile_runtime_available"] = bool(S.torch_compile_runtime_available())
except Exception as e:
    out["speed_error"] = repr(e)[:300]
x = torch.randn(4096, 4096, device = "cuda", dtype = torch.bfloat16)
for _ in range(3): x @ x
torch.cuda.synchronize()
import time
t = time.perf_counter()
for _ in range(20): x @ x
torch.cuda.synchronize(); out["gemm_tflops"] = round(20 * 2 * 4096**3 / (time.perf_counter() - t) / 1e12, 2)
print("K2WJSON " + json.dumps(out))
"""


def item_wsmoke(ctx, obs):
    obs["wsmoke"] = run_code(ctx, WSMOKE, [ctx["base_backend"]], timeout = 900, tag = "wsmoke", marker = "K2WJSON ")
    ctx["save"]()
    if not str(obs["wsmoke"].get("arch") or "").startswith("gfx1151"):
        raise RuntimeError(f"smoke failed: {json.dumps(obs['wsmoke'])[:600]}")


ARMS = {
    "A": {"tree": "base", "load": {"model_kind": "pipeline"}, "args": [], "prompts": 5},
    "B": {"tree": "base", "load": {"model_kind": "pipeline", "speed_mode": "eager"}, "args": []},
    "C": {"tree": "base", "load": {"model_kind": "pipeline", "speed_mode": "eager"}, "args": ["--sdpa-contig"]},
    "D": {"tree": "head", "load": {"model_kind": "pipeline"}, "args": []},
    # a host where compile never engages (the env switch stands in for no Triton / a failed probe)
    "E": {"tree": "base", "load": {"model_kind": "pipeline"}, "args": [], "env": {"UNSLOTH_DIFFUSION_ROCM_COMPILE": "0"}},
    "F": {"tree": "head", "load": {"model_kind": "pipeline"}, "args": [], "env": {"UNSLOTH_DIFFUSION_ROCM_COMPILE": "0"}},
}


def _arm(ctx, arm: str, tag: str) -> dict:
    spec = ARMS[arm]
    tree = ctx["base_backend"] if spec["tree"] == "base" else ctx["backend"]
    od = Path(ctx["work"]) / "krea"
    od.mkdir(parents = True, exist_ok = True)
    args = ["--root", tree, "--kind", "image", "--model", KREA, "--tag", tag, "--out", od,
            "--load", json.dumps(spec["load"]), "--gen", json.dumps(GEN), "--prompts", str(spec.get("prompts", 3)),
            "--warmup", "1",
            *spec["args"]]
    rec = run_py(ctx, K2W / "win_arm.py", args, od / tag / "record.json", timeout = 3 * 3600, tag = tag,
                 extra_env = spec.get("env"))
    rec.update(arm = arm, tree = spec["tree"])
    return rec


def item_krea(ctx, obs):
    obs["krea_prefetch"] = {k: v for k, v in prefetch(ctx, KREA, PATTERNS).items()
                            if k in ("rc", "path", "wall_s", "tail", "missing")}
    ctx["save"]()
    rows = []
    for i, arm in enumerate(ORDER):
        r = _arm(ctx, arm, f"krea_{i}_{arm}")
        r["i"] = i
        # keep the record lean in obs: the full record (with images) stays in the uploaded work dir
        for k in ("proc_load", "proc_end", "proc_dropped", "flags_load", "status_multigpu"):
            r.pop(k, None)
        if isinstance(r.get("i8_log"), list):
            r["i8_log"] = r["i8_log"][-80:]
        rows.append(r)
        obs["krea"] = rows
        ctx["save"]()


ITEMS = {"wsmoke": item_wsmoke, "krea": item_krea}
