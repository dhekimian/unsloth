#!/usr/bin/env python3
"""G264: one Unsloth process on gfx1151 (Linux or Windows). Observes only; JSON to --out.

The BLAS route comes from the environment the orchestrator sets (UNSLOTH_ROCM_PREFER_ROCBLAS / TORCH_BLAS_PREFER_*),
so every arm is a fresh process with the same seed, data and steps. Recorded in every mode: preferred_blas_library()
right after `import unsloth` and again after get_peft_model / full-finetune load (where prepare_model_for_training ran),
plus unsloth_zoo.rocm_blas.ROCM_BLAS_STATE when the module exists.
  time    warmup steps, then timed steps (synchronised wall time), losses, step-1 grads vs --grads-ref
  ref     one step (fp32 model, no optimizer step): loss and step-1 grads written to --grads-ref
  kern    one profiled step after warmup: GEMM kernel names and device time
  decode  greedy generate, tokens/s, output ids hash
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--model", required = True)
ap.add_argument("--out", required = True)
ap.add_argument("--mode", choices = ("time", "ref", "kern", "decode"), required = True)
ap.add_argument("--full", action = "store_true", help = "full finetuning instead of LoRA r=16")
ap.add_argument("--bs", type = int, default = 4)
ap.add_argument("--seq", type = int, default = 1024)
ap.add_argument("--warmup", type = int, default = 3)
ap.add_argument("--steps", type = int, default = 8)
ap.add_argument("--seed", type = int, default = 3407)
ap.add_argument("--grads-ref", default = None)
ap.add_argument("--new-tokens", type = int, default = 128)
args = ap.parse_args()

BLAS_ENV = ("TORCH_BLAS_PREFER_HIPBLASLT", "TORCH_BLAS_PREFER_CUBLASLT", "DISABLE_ADDMM_HIP_LT", "DISABLE_ADDMM_CUDA_LT",
            "UNSLOTH_ROCM_PREFER_ROCBLAS", "HIPBLASLT_WORKSPACE_SIZE")
res: dict = {"mode": args.mode, "model": args.model, "bs": args.bs, "seq": args.seq, "full": args.full, "stage": "start",
             "blas_env_at_start": {k: os.environ.get(k) for k in BLAS_ENV}}
GEMM_KERNEL = re.compile(r"Cijk_|gemm|Gemm|GEMM|rocblas|hipblaslt|Tensile|_mm_", re.I)


def dump():
    with open(args.out, "w", encoding = "utf-8") as fh:
        json.dump(res, fh, indent = 2, default = str)


def pref(torch):
    try:
        return str(torch.backends.cuda.preferred_blas_library())
    except Exception as e:  # noqa: BLE001
        return f"ERR {e!r}"


def zoo_state():
    m = sys.modules.get("unsloth_zoo.rocm_blas")
    return dict(getattr(m, "ROCM_BLAS_STATE", {})) if m else None


def flat_grads(torch, params):
    flat = torch.cat([q.grad.detach().float().reshape(-1) for q in params if q.grad is not None])
    return flat[::101].contiguous() if args.full else flat


def main():
    import torch
    torch.manual_seed(args.seed)
    from unsloth import FastLanguageModel  # noqa: E402  (Unsloth before transformers)
    import transformers
    res["pref_after_import"] = pref(torch)
    res["zoo_state_after_import"] = zoo_state()
    p = torch.cuda.get_device_properties(0)
    res["versions"] = {"torch": torch.__version__, "hip": torch.version.hip, "arch": getattr(p, "gcnArchName", None),
                       "device": p.name, "python": sys.version.split()[0], "platform": sys.platform,
                       "transformers": transformers.__version__}
    for m in ("unsloth", "unsloth_zoo", "peft", "trl"):
        mod = sys.modules.get(m) or __import__(m)
        res["versions"][m] = getattr(mod, "__version__", None)
        res["versions"][m + "_file"] = getattr(mod, "__file__", None)
    res["stage"] = "load"
    dump()
    dtype = torch.float32 if args.mode == "ref" else torch.bfloat16
    model, tok = FastLanguageModel.from_pretrained(args.model, max_seq_length = max(args.seq, 256), dtype = dtype,
                                                   load_in_4bit = False, full_finetuning = args.full)
    if not args.full and args.mode != "decode":
        model = FastLanguageModel.get_peft_model(
            model, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none",
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing = "unsloth", random_state = args.seed)
    res["pref_after_prepare"] = pref(torch)
    res["zoo_state_after_prepare"] = zoo_state()
    res["blas_env_after_prepare"] = {k: os.environ.get(k) for k in BLAS_ENV}
    dev = "cuda"
    g = torch.Generator().manual_seed(args.seed)
    vocab = int(model.config.vocab_size)
    if args.mode == "decode":
        FastLanguageModel.for_inference(model)
        ids = torch.randint(0, min(vocab, 150000), (1, 64), generator = g).to(dev)
        kw = dict(do_sample = False, use_cache = True, pad_token_id = tok.eos_token_id if hasattr(tok, "eos_token_id") else None)
        model.generate(input_ids = ids, attention_mask = torch.ones_like(ids), max_new_tokens = 16, min_new_tokens = 16, **kw)
        times, outs = [], []
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            o = model.generate(input_ids = ids, attention_mask = torch.ones_like(ids), max_new_tokens = args.new_tokens,
                               min_new_tokens = args.new_tokens, **kw)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            outs.append(o[0, ids.shape[1]:].tolist())
        res["decode_s"] = times
        res["tok_per_s"] = [args.new_tokens / t for t in times]
        res["median_tok_per_s"] = sorted(res["tok_per_s"])[1]
        res["out_sha"] = hashlib.sha256(json.dumps(outs[0]).encode("utf-8")).hexdigest()[:16]
        res["outs_identical"] = all(o == outs[0] for o in outs)
        res["pref_at_end"] = pref(torch)
        res["stage"] = "done"
        return
    model.train()
    params = [q for q in model.parameters() if q.requires_grad]
    res["n_trainable"] = sum(q.numel() for q in params)
    res["trainable_dtypes"] = sorted({str(q.dtype) for q in params})
    opt = torch.optim.AdamW(params, lr = 2e-5 if args.full else 2e-4, weight_decay = 0.0)
    total = 1 if args.mode == "ref" else args.warmup + (1 if args.mode == "kern" else args.steps)
    batches = [torch.randint(0, min(vocab, 150000), (args.bs, args.seq), generator = g) for _ in range(max(total, 1))]
    losses, times = [], []

    def step(i, do_opt = True):
        ids = batches[i].to(dev, non_blocking = True)
        out = model(input_ids = ids, attention_mask = torch.ones_like(ids), labels = ids)
        out.loss.backward()
        if i == 0:
            flat = flat_grads(torch, params)
            res["step1_grad_norm"] = float(flat.norm())
            res["step1_grad_finite"] = bool(torch.isfinite(flat).all())
            ref = args.grads_ref
            if ref and args.mode == "ref":
                torch.save({"flat": flat.cpu(), "loss": float(out.loss.detach())}, ref)
                res["wrote_ref"] = ref
            elif ref and os.path.isfile(ref):
                r = torch.load(ref, map_location = dev)
                rf = r["flat"].to(dev)
                if rf.numel() == flat.numel():
                    d = flat - rf
                    res["step1_vs_fp32"] = {"rel_l2": float(d.norm() / rf.norm().clamp_min(1e-30)),
                                            "cos": float(torch.nn.functional.cosine_similarity(flat, rf, dim = 0)),
                                            "max_abs": float(d.abs().max()), "ref_loss": r["loss"],
                                            "loss_abs_diff": abs(float(out.loss.detach()) - r["loss"])}
                else:
                    res["step1_vs_fp32"] = {"error": f"numel {flat.numel()} vs ref {rf.numel()}"}
            if args.mode != "ref":
                # This run's own step-1 grads, so the orchestrator can compare routes with each other.
                torch.save(flat.cpu(), args.out + ".grads.pt")
            del flat
        if do_opt:
            opt.step()
        opt.zero_grad(set_to_none = True)
        return out.loss.detach()

    res["stage"] = "train"
    dump()
    torch.cuda.reset_peak_memory_stats()
    if args.mode == "ref":
        losses.append(float(step(0, do_opt = False)))
    else:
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
        n = len(st)
        res["step_s"] = times[args.warmup:]
        res["median_step_s"] = st[n // 2] if n % 2 else 0.5 * (st[n // 2 - 1] + st[n // 2])
        res["tokens_per_step"] = args.bs * args.seq
    elif args.mode == "kern":
        from torch.autograd import DeviceType
        from torch.profiler import ProfilerActivity, profile
        torch.cuda.synchronize()
        with profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            losses.append(float(step(args.warmup)))
            torch.cuda.synchronize()
        kern: dict = {}
        total = 0.0
        for e in prof.events():
            if e.device_type != DeviceType.CUDA or e.name.startswith("## "):
                continue
            us = float(e.time_range.elapsed_us())
            total += us
            k = kern.setdefault(e.name, [0.0, 0])
            k[0] += us
            k[1] += 1
        gemm = {k: v for k, v in kern.items() if GEMM_KERNEL.search(k)}
        res["gpu_kernel_ms"] = total / 1000
        res["gemm_kernel_ms"] = sum(v[0] for v in gemm.values()) / 1000
        # hipBLASLt solution kernels carry "UserArgs" in their Tensile names; rocBLAS ones do not (naming heuristic).
        res["userargs_gemm_ms"] = sum(v[0] for k, v in gemm.items() if "UserArgs" in k) / 1000
        res["top_gemm_kernels"] = [{"name": k[:200], "ms": v[0] / 1000, "calls": v[1]}
                                   for k, v in sorted(gemm.items(), key = lambda kv: -kv[1][0])[:25]]
    res["losses"] = losses
    res["losses_finite"] = all(x == x and abs(x) != float("inf") for x in losses)
    res["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    res["pref_at_end"] = pref(torch)
    res["stage"] = "done"


try:
    main()
except Exception as e:  # noqa: BLE001
    res["error"] = f"{type(e).__name__}: {e}"
    res["traceback"] = traceback.format_exc()[-4000:]
dump()
