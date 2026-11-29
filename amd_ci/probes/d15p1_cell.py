#!/usr/bin/env python3
"""D15-P1: one bf16 LoRA training process through Unsloth on gfx1151. Observes only; JSON to --out.

TunableOp state comes from the environment the orchestrator sets (PYTORCH_TUNABLEOP_*), so every arm is a fresh
process with the same seed, data and steps:
  mode time    warmup steps, then timed steps (synchronised wall time per step), losses, step-1 grads
  mode prof    warmup steps, then torch.profiler over --prof-steps steps: GPU kernel time, GEMM share, per-op-shape
  mode record  a few steps with RECORD_UNTUNED on (the orchestrator's env): the GEMM signature list
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--model", required = True)
ap.add_argument("--out", required = True)
ap.add_argument("--mode", choices = ("time", "prof", "record"), required = True)
ap.add_argument("--bs", type = int, default = 4)
ap.add_argument("--seq", type = int, default = 1024)
ap.add_argument("--warmup", type = int, default = 3)
ap.add_argument("--steps", type = int, default = 10)
ap.add_argument("--prof-steps", type = int, default = 2)
ap.add_argument("--seed", type = int, default = 3407)
ap.add_argument("--grads-ref", default = None, help = "step-1 grads of the reference run (.pt); written if absent")
ap.add_argument("--trace", default = None, help = "chrome trace path (prof mode)")
args = ap.parse_args()

res: dict = {"mode": args.mode, "model": args.model, "bs": args.bs, "seq": args.seq, "stage": "start",
             "tunable_env": {k: v for k, v in os.environ.items() if k.startswith("PYTORCH_TUNABLEOP_")}}


def dump():
    with open(args.out, "w", encoding = "utf-8") as fh:
        json.dump(res, fh, indent = 2, default = str)


GEMM_OPS = ("aten::mm", "aten::addmm", "aten::addmm_", "aten::bmm", "aten::baddbmm", "aten::baddbmm_",
            "aten::_addmm_activation", "aten::addbmm")
GEMM_KERNEL = re.compile(r"Cijk_|gemm|Gemm|GEMM|rocblas|hipblaslt|Tensile|triton_tem|_mm_", re.I)


def main():
    import torch
    torch.manual_seed(args.seed)
    from unsloth import FastLanguageModel  # noqa: E402  (Unsloth before transformers)
    import transformers  # noqa: F401

    p = torch.cuda.get_device_properties(0)
    res["versions"] = {"torch": torch.__version__, "hip": torch.version.hip, "arch": getattr(p, "gcnArchName", None),
                       "device": p.name, "python": sys.version.split()[0],
                       "transformers": transformers.__version__}
    for m in ("unsloth", "unsloth_zoo", "peft", "trl"):
        mod = sys.modules.get(m) or __import__(m)
        res["versions"][m] = getattr(mod, "__version__", None)
        res["versions"][m + "_file"] = getattr(mod, "__file__", None)
    try:
        res["preferred_blas_library"] = str(torch.backends.cuda.preferred_blas_library())
    except Exception as e:  # noqa: BLE001
        res["preferred_blas_library"] = f"ERR {e!r}"
    res["blas_env"] = {k: os.environ.get(k) for k in ("TORCH_BLAS_PREFER_HIPBLASLT", "TORCH_BLAS_PREFER_CUBLASLT",
                                                      "DISABLE_ADDMM_HIP_LT", "UNSLOTH_ROCM_PREFER_ROCBLAS")}
    tun = torch.cuda.tunable
    table = os.environ.get("D15P1_TABLE")
    if table:
        # Explicit read: torch's lazy load of PYTORCH_TUNABLEOP_FILENAME did not populate the results (smoke run 2,
        # n_results 0 with the env set), so the tuned arm loads the table itself, read-only, tuning off.
        tun.enable(True)
        tun.tuning_enable(False)
        res["table_read"] = tun.read_file(table)
        res["table_loaded"] = len(list(tun.get_results() or ()))
        if not res["table_loaded"]:
            raise RuntimeError(f"tuned table {table} loaded 0 results")
    res["stage"] = "load"
    dump()
    model, tok = FastLanguageModel.from_pretrained(args.model, max_seq_length = args.seq, dtype = torch.bfloat16,
                                                   load_in_4bit = False, full_finetuning = False)
    model = FastLanguageModel.get_peft_model(
        model, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none",
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing = "unsloth", random_state = args.seed)
    model.train()
    params = [q for q in model.parameters() if q.requires_grad]
    res["n_trainable"] = sum(q.numel() for q in params)
    res["trainable_dtypes"] = sorted({str(q.dtype) for q in params})
    opt = torch.optim.AdamW(params, lr = 2e-4, weight_decay = 0.0)
    g = torch.Generator().manual_seed(args.seed)
    vocab = int(model.config.vocab_size)
    total = args.warmup + (args.prof_steps if args.mode == "prof" else args.steps if args.mode == "time" else 0)
    total = max(total, 3)
    # One distinct batch per step, identical across processes.
    batches = [torch.randint(0, min(vocab, 150000), (args.bs, args.seq), generator = g) for _ in range(total)]
    dev = "cuda"
    losses, times = [], []

    def step(i):
        ids = batches[i].to(dev, non_blocking = True)
        out = model(input_ids = ids, attention_mask = torch.ones_like(ids), labels = ids)
        out.loss.backward()
        if i == 0:
            flat = torch.cat([q.grad.detach().float().reshape(-1) for q in params if q.grad is not None])
            res["step1_grad_norm"] = float(flat.norm())
            res["step1_n_grads"] = int(flat.numel())
            ref = args.grads_ref
            if ref:
                if os.path.isfile(ref):
                    r = torch.load(ref, map_location = dev)
                    if r.numel() == flat.numel():
                        d = (flat - r)
                        res["step1_grad_vs_ref"] = {"rel_l2": float(d.norm() / r.norm().clamp_min(1e-30)),
                                                    "cos": float(torch.nn.functional.cosine_similarity(flat, r, dim = 0)),
                                                    "max_abs": float(d.abs().max()), "ref": ref}
                    else:
                        res["step1_grad_vs_ref"] = {"error": f"numel {flat.numel()} vs ref {r.numel()}"}
                else:
                    torch.save(flat.cpu(), ref)
                    res["step1_grad_vs_ref"] = {"wrote_ref": ref}
            del flat
        opt.step()
        opt.zero_grad(set_to_none = True)
        return out.loss.detach()

    res["stage"] = "train"
    dump()
    torch.cuda.reset_peak_memory_stats()
    for i in range(args.warmup):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        losses.append(float(step(i)))
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    res["warmup_s"] = times[:]
    if args.mode == "time":
        for i in range(args.warmup, args.warmup + args.steps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            losses.append(float(step(i)))
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        st = sorted(times[args.warmup:])
        res["step_s"] = times[args.warmup:]
        res["median_step_s"] = st[len(st) // 2] if len(st) % 2 else 0.5 * (st[len(st) // 2 - 1] + st[len(st) // 2])
        res["tokens_per_step"] = args.bs * args.seq
    elif args.mode == "prof":
        from torch.profiler import ProfilerActivity, profile
        torch.cuda.synchronize()
        with profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes = True) as prof:
            for i in range(args.warmup, args.warmup + args.prof_steps):
                losses.append(float(step(i)))
            torch.cuda.synchronize()
        res["stage"] = "analyse"
        dump()
        analyse(prof, torch)
        if args.trace:
            try:
                prof.export_chrome_trace(args.trace)
            except Exception as e:  # noqa: BLE001
                res["trace_error"] = repr(e)
    res["losses"] = losses
    res["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    try:
        res["tunable"] = {"enabled": tun.is_enabled(), "tuning": tun.tuning_is_enabled(),
                          "record_untuned": tun.record_untuned_is_enabled() if hasattr(tun, "record_untuned_is_enabled") else None,
                          "n_results": len(list(tun.get_results() or ())),
                          "validators": [list(v) for v in (tun.get_validators() or ())],
                          "filename": tun.get_filename()}
        res["tunable"]["results_sample"] = [list(map(str, r)) for r in list(tun.get_results() or ())[:5]]
    except Exception as e:  # noqa: BLE001
        res["tunable"] = {"error": repr(e)}
    res["stage"] = "done"


def analyse(prof, torch):
    from torch.autograd import DeviceType
    kern: dict = {}
    ann: dict = {}
    total = 0.0
    n = 0
    for e in prof.events():
        if e.device_type != DeviceType.CUDA:
            continue
        if e.name.startswith("## "):
            # gpu_user_annotation ranges (e.g. "## Call CompiledFxGraph ##") span the kernels they contain
            ann[e.name] = ann.get(e.name, 0.0) + float(e.time_range.elapsed_us())
            continue
        us = float(e.time_range.elapsed_us())
        total += us
        n += 1
        k = kern.setdefault(e.name, [0.0, 0])
        k[0] += us
        k[1] += 1
    gemm_us = sum(v[0] for name, v in kern.items() if GEMM_KERNEL.search(name))
    steps = max(args.prof_steps, 1)
    res["gpu_kernel_ms_per_step"] = total / 1000 / steps
    res["gemm_kernel_ms_per_step"] = gemm_us / 1000 / steps
    res["gemm_kernel_share"] = gemm_us / total if total else None
    res["n_device_events"] = n
    res["annotations_ms_per_step"] = {k[:120]: v / 1000 / steps for k, v in sorted(ann.items(), key = lambda kv: -kv[1])[:20]}
    top = sorted(kern.items(), key = lambda kv: -kv[1][0])[:60]
    res["top_kernels"] = [{"name": k[:220], "ms_per_step": v[0] / 1000 / steps, "calls_per_step": v[1] / steps,
                           "gemm": bool(GEMM_KERNEL.search(k))} for k, v in top]
    rows = []
    op_total = 0.0
    for a in prof.key_averages(group_by_input_shape = True):
        if a.key not in GEMM_OPS:
            continue
        self_dev = getattr(a, "self_device_time_total", None)
        if self_dev is None:
            self_dev = getattr(a, "self_cuda_time_total", 0.0)
        op_total += float(self_dev)
        rows.append({"op": a.key, "shapes": str(a.input_shapes), "calls_per_step": a.count / steps,
                     "self_dev_ms_per_step": float(self_dev) / 1000 / steps})
    rows.sort(key = lambda r: -r["self_dev_ms_per_step"])
    res["gemm_ops"] = rows
    res["gemm_op_ms_per_step"] = op_total / 1000 / steps
    res["gemm_op_share"] = op_total / total if total else None


try:
    main()
except Exception as e:  # noqa: BLE001
    res["error"] = f"{type(e).__name__}: {e}"
    res["traceback"] = traceback.format_exc()[-4000:]
dump()
