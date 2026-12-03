#!/usr/bin/env python3
"""Probe: two Windows ROCm correctness paths in Studio, per state. Observes only (judged by criteria/r30_win_pair.py).

  ltx_te     The LTX-2.5 Gemma 4 text-encoder worker (core/inference/video_ltx25_te_worker.run_text_encoder_worker), run
             in-process on the GPU through its own queues and its own _load, on a small random Gemma 4 Unified encoder
             built from the real LTX-2.5 text_encoder config (6 layers: 5 sliding at head 256, 1 global at head 512,
             same heads / KV heads; tokenizer from the public unsloth/gemma-4-E2B-it). Records: whether F.sdpa carries the
             wide-head guard after the worker starts, which aten attention op ran at which head dim (profiled), whether
             the embeddings are finite, and their relative L2 error against the same encode pinned to the math backend.
  h3_scheme  install_torchao_windows_rocm_stub() as the Studio server does, then MiniMax-H3-Image resolve_dit_scheme in
             Auto with budgets where bf16 does not fit. If it picks a torchao scheme, quantize_block_ runs on a tiny block
             and the stub's quantize_ calls are counted (the call a real load would make).

Each task runs in its own process with cwd and sys.path = the state's studio/backend (recorded and checked). JSON to
--out only.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOKENIZER_REPO = "unsloth/gemma-4-E2B-it"
SDPA_OPS = (
    "aten::_scaled_dot_product_flash_attention",
    "aten::_scaled_dot_product_efficient_attention",
    "aten::_scaled_dot_product_attention_math",
    "aten::_scaled_dot_product_cudnn_attention",
    "aten::_scaled_dot_product_flash_attention_for_cpu",
)
PROMPTS = [
    "A red fox runs across a snowy field at dawn, camera tracking low to the ground.",
    "Close-up of rain drops sliding down a window, city lights blurred behind the glass.",
    "An old fisherman mends a net on a wooden pier while gulls circle overhead.",
    "A drone shot rising over a green valley with a river winding toward the mountains.",
]
LENGTHS = (256, 1024)


def _write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent = 2, default = str), encoding = "utf-8")


def _env(res: dict) -> None:
    import torch

    res["platform"] = sys.platform
    res["torch"] = torch.__version__
    res["hip"] = getattr(torch.version, "hip", None)
    res["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        res["arch"] = getattr(p, "gcnArchName", "").split(":")[0]
        res["device_name"] = p.name


def _op_counts(prof) -> dict:
    counts: dict = {}
    for ev in prof.events():
        if ev.name in SDPA_OPS:
            shapes = getattr(ev, "input_shapes", None) or []
            head = shapes[0][-1] if shapes and shapes[0] else None
            key = f"{ev.name.split('::')[-1]}@{head}"
            counts[key] = counts.get(key, 0) + 1
    return counts


def _build_pack(root: Path) -> None:
    """tokenizer/ + text_encoder/ like the Diffusers pack, random weights (seed 0, CPU, so both states match)."""
    import torch
    import transformers
    from huggingface_hub import hf_hub_download

    tok_dir = root / "tokenizer"
    tok_dir.mkdir(parents = True)
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        src = hf_hub_download(TOKENIZER_REPO, name, token = False)
        (tok_dir / name).write_bytes(Path(src).read_bytes())
    cfg = json.loads((HERE / "r30_ltx_te_config.json").read_text(encoding = "utf-8"))
    config = transformers.Gemma4UnifiedConfig(**cfg)
    torch.manual_seed(0)
    model = transformers.Gemma4UnifiedForConditionalGeneration(config).to(torch.bfloat16)
    model.save_pretrained(str(root / "text_encoder"))


def task_ltx_te(res: dict, backend: str) -> None:
    import queue

    import torch
    import torch.nn.functional as F
    import transformers

    _env(res)
    res["transformers"] = transformers.__version__
    from core.inference import video_ltx25_te_worker as worker

    res["module_file"] = worker.__file__
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"  # cpu: harness smoke only
    work = Path(tempfile.mkdtemp(prefix = "r30te_"))
    _build_pack(work / "pack")
    (work / "sidecar").mkdir()
    captured: dict = {}
    real_load = worker._load

    def load(config):
        tok, model = real_load(config)
        captured["tok"], captured["model"] = tok, model
        return tok, model

    worker._load = load
    config = {
        "venv_dir": str(work / "sidecar"),
        "repo": str(work / "pack"),
        "device": dev,
        "resident": True,
        "dtype": "bfloat16",
        "local_files_only": True,
    }
    cmd, resp = queue.Queue(), queue.Queue()
    for i, n in enumerate(LENGTHS):
        cmd.put({"type": "encode", "id": i, "prompts": PROMPTS, "max_sequence_length": n})
    cmd.put({"type": "shutdown"})
    from torch.profiler import ProfilerActivity, profile

    t0 = time.time()
    with profile(activities = [ProfilerActivity.CPU], record_shapes = True) as prof:
        worker.run_text_encoder_worker(cmd_queue = cmd, resp_queue = resp, config = config)
    res["worker_s"] = round(time.time() - t0, 1)
    res["sdpa_ops"] = _op_counts(prof)
    res["guard_installed"] = bool(
        getattr(F.scaled_dot_product_attention, "_unsloth_windows_rocm_wide_head_guard", False)
    )
    msgs = []
    while not resp.empty():
        msgs.append(resp.get_nowait())
    res["messages"] = [{k: v for k, v in m.items() if k not in ("embeds", "mask", "stack")} for m in msgs]
    errors = [m for m in msgs if m.get("type") == "error"]
    if errors:
        res["worker_error"] = errors[0].get("error")
        res["worker_stack"] = errors[0].get("stack")
        return
    embeds = {m["id"]: m for m in msgs if m.get("type") == "embeds"}
    from torch.nn.attention import SDPBackend, sdpa_kernel

    per = []
    for i, n in enumerate(LENGTHS):
        got = embeds[i]["embeds"].float()
        with sdpa_kernel([SDPBackend.MATH]):
            ref, _mask, _ = worker._encode_on(captured["tok"], captured["model"], config, PROMPTS, n)
        ref = ref.float()
        finite = bool(torch.isfinite(got).all())
        diff = (got - ref)
        rel = float(diff.nan_to_num(nan = 1e30, posinf = 1e30, neginf = 1e30).norm() / ref.norm().clamp_min(1e-12))
        per.append({
            "max_len": n,
            "shape": list(got.shape),
            "finite": finite,
            "ref_finite": bool(torch.isfinite(ref).all()),
            "nonfinite_count": int((~torch.isfinite(got)).sum()),
            "rel_l2_vs_math": rel,
            "max_abs_vs_math": float(diff.abs().nan_to_num(nan = 1e30).max()),
        })
    res["encodes"] = per


def task_h3_scheme(res: dict, backend: str) -> None:
    import torch

    _env(res)
    from core._torchao_stub import install_torchao_windows_rocm_stub, is_stubbed

    install_torchao_windows_rocm_stub()
    res["torchao_stubbed"] = is_stubbed("torchao")
    from core.inference import diffusion_minimax_h3_image as h3i

    res["module_file"] = h3i.__file__
    calls = {"n": 0}
    tq = sys.modules.get("torchao.quantization")
    if tq is None:
        import torchao.quantization as tq  # noqa: F811
    real_quantize = getattr(tq, "quantize_")

    def counted(*a, **k):
        calls["n"] += 1
        return real_quantize(*a, **k)

    tq.quantize_ = counted
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    picks = []
    for vram in (40.0, 24.0):
        scheme, reason = h3i.resolve_dit_scheme(None, device = dev, vram_gb = vram, host_gb = 512.0)
        picks.append({"vram_gb": vram, "scheme": scheme, "reason": reason})
    res["auto"] = picks
    scheme = next((p["scheme"] for p in picks if p["scheme"]), None)
    res["quantize_attempted"] = scheme is not None
    if scheme is not None:
        from torch import nn

        block = nn.Module()
        for name in h3i.QUANT_LINEAR_SUFFIXES:
            parent = block
            parts = name.split(".")
            for p in parts[:-1]:
                if not hasattr(parent, p):
                    parent.add_module(p, nn.Module())
                parent = getattr(parent, p)
            parent.add_module(parts[-1], nn.Linear(256, 256, dtype = torch.bfloat16))
        try:
            res["quantized_linears"] = h3i.quantize_block_(block, scheme, device = dev)
            lin = dict(block.named_modules())[h3i.QUANT_LINEAR_SUFFIXES[0]]
            res["weight_type_after"] = type(lin.weight).__name__ + "/" + type(lin.weight.data).__name__
            res["quantize_outcome"] = "returned"
        except Exception as exc:  # noqa: BLE001 -- observed, judged by criteria
            res["quantize_outcome"] = f"raised {type(exc).__name__}: {exc}"[:400]
    res["stub_quantize_calls"] = calls["n"]


TASKS = {"ltx_te": task_ltx_te, "h3_scheme": task_h3_scheme}


def run_task(args) -> int:
    backend = str(Path(args.checkout) / "studio" / "backend")
    sys.path.insert(0, backend)
    os.chdir(backend)
    res: dict = {"task": args.task, "backend": backend}
    try:
        TASKS[args.task](res, backend)
        res["ok"] = not res.get("worker_error")
    except Exception as exc:  # noqa: BLE001 -- observed, judged by criteria
        res["ok"] = False
        res["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        res["traceback"] = traceback.format_exc()[-6000:]
    mf = res.get("module_file")
    res["module_in_checkout"] = bool(mf) and os.path.normcase(os.path.abspath(mf)).startswith(
        os.path.normcase(os.path.abspath(backend))
    )
    _write(Path(args.out), res)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--task")
    ap.add_argument("--only", nargs = "*", default = list(TASKS))
    args, _ = ap.parse_known_args()
    args.out = str(Path(args.out).resolve())
    args.checkout = str(Path(args.checkout).resolve())
    if args.task:
        return run_task(args)
    obs: dict = {"state": args.state, "checkout": args.checkout}
    env = dict(os.environ)
    env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    env["TORCHDYNAMO_DISABLE"] = "1"  # the Windows boxes have no MSVC; nothing here compiles
    env.pop("HF_TOKEN", None)
    out_dir = Path(args.out).parent
    for task in args.only:
        tout = out_dir / f"{args.state}_{task}.json"
        log = out_dir / f"{args.state}_{task}.log"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--state", args.state, "--checkout", args.checkout,
               "--out", str(tout), "--task", task]
        t0 = time.time()
        with open(log, "w", encoding = "utf-8") as fh:
            try:
                rc = subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, env = env, timeout = 1800).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        try:
            data = json.loads(tout.read_text(encoding = "utf-8"))
        except Exception as exc:  # noqa: BLE001
            data = {"ok": False, "error": f"no result ({exc})",
                    "log_tail": log.read_text(encoding = "utf-8", errors = "replace")[-4000:]}
        data["rc"] = rc
        data["seconds"] = round(time.time() - t0, 1)
        obs[task] = data
    _write(Path(args.out), obs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
