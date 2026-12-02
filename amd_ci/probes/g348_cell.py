#!/usr/bin/env python3
"""G348 X66 cell: one arm (the unsloth-zoo checkout on PYTHONPATH) on the unsloth_triton MoE path. Observes only:
JSON to --out.

block: a real-dims Qwen3-VL-30B-A3B MoE block (hidden 2048, moe_intermediate 768, 128 experts, top-8, bf16, random
       weights, frozen experts, X requires grad): the two expert weight transposes the forward does (the arm's own
       helper when it has one, else the ATen copy), block fwd, block fwd+bwd, and a profiled fwd+bwd.
sweep: (head only) the Triton transpose alone at a few tile shapes, as GB/s.
e2e:   a LoRA training step of a 4-layer Qwen3-VL-MoE text decoder at real layer dims (vocab 151936), PEFT LoRA r16
       on q/k/v/o and on the expert banks (target_parameters), gradient checkpointing (one replay per layer), AdamW,
       bsz 1 x --seq tokens. Step times, losses, LoRA grad norms, engagement counters.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--sections", default = "block,sweep,e2e")
    ap.add_argument("--tokens", default = "4096,8192")
    ap.add_argument("--iters", type = int, default = 10)
    ap.add_argument("--rounds", type = int, default = 5)
    ap.add_argument("--layers", type = int, default = 4)
    ap.add_argument("--seq", type = int, default = 4096)
    ap.add_argument("--steps", type = int, default = 10)
    ap.add_argument("--warmup", type = int, default = 2)
    ap.add_argument("--small", action = "store_true", help = "toy dims (harness check only)")
    args = ap.parse_args()
    sections = set(args.sections.split(","))
    res: dict = {"stage": "start"}

    def dump():
        with open(args.out, "w", encoding = "utf-8") as fh:
            json.dump(res, fh, indent = 2, default = str)

    dump()
    try:
        import unsloth  # noqa: F401
        import torch
        import unsloth_zoo
        from transformers.models.qwen3_vl_moe import modeling_qwen3_vl_moe as m
        from unsloth_zoo.temporary_patches.moe_utils import select_moe_backend
        try:
            from unsloth_zoo.temporary_patches import moe_weight_transpose as mwt
        except Exception:
            mwt = None
        res["has_helper"] = mwt is not None
        res["moe_backend"] = str(select_moe_backend())
        props = torch.cuda.get_device_properties(0)
        res["env"] = {"torch": torch.__version__, "hip": torch.version.hip, "device": torch.cuda.get_device_name(0),
                      "arch": getattr(props, "gcnArchName", None), "zoo_file": unsloth_zoo.__file__,
                      "unsloth_file": unsloth.__file__,
                      "UNSLOTH_MOE_TRITON_TRANSPOSE": os.environ.get("UNSLOTH_MOE_TRITON_TRANSPOSE"),
                      "UNSLOTH_MOE_BACKEND": os.environ.get("UNSLOTH_MOE_BACKEND")}
        try:
            from unsloth_zoo.temporary_patches.qwen3_vl_moe import patch_qwen3_vl_moe
            patch_qwen3_vl_moe()
        except Exception as e:  # noqa: BLE001
            res["patch_error"] = repr(e)
        if args.small:
            dims = dict(hidden_size = 256, moe_intermediate_size = 128, num_experts = 16, num_experts_per_tok = 4,
                        intermediate_size = 512, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 64,
                        vocab_size = 1024)
        else:
            dims = dict(hidden_size = 2048, moe_intermediate_size = 768, num_experts = 128, num_experts_per_tok = 8,
                        intermediate_size = 6144, num_attention_heads = 32, num_key_value_heads = 4, head_dim = 128,
                        vocab_size = 151936)
        H = dims["hidden_size"]

        def stats():
            return dict(mwt.MOE_WEIGHT_TRANSPOSE_STATS) if mwt is not None else None

        ev = lambda: torch.cuda.Event(enable_timing = True)  # noqa: E731

        def timed(fn, iters):
            fn()
            torch.cuda.synchronize()
            s, e = ev(), ev()
            s.record()
            for _ in range(iters):
                fn()
            e.record()
            torch.cuda.synchronize()
            return s.elapsed_time(e) / iters

        res["stage"] = "imported"
        dump()

        if "block" in sections:
            cfg = m.Qwen3VLMoeTextConfig(num_hidden_layers = 1, **dims)
            torch.manual_seed(0)
            blk = m.Qwen3VLMoeTextSparseMoeBlock(cfg).to("cuda", torch.bfloat16)
            for p in blk.parameters():
                with torch.no_grad():
                    p.normal_(0, 0.02)
                p.requires_grad_(False)
            ex = blk.experts
            res["experts"] = {"class": type(ex).__name__, "forward_module": getattr(type(ex).forward, "__module__", None),
                              "gate_up_proj": list(ex.gate_up_proj.shape), "down_proj": list(ex.down_proj.shape)}
            tr = mwt.transpose_expert_bank if mwt is not None else (lambda w: w.transpose(-2, -1).contiguous())

            def copies():
                return tr(ex.gate_up_proj), tr(ex.down_proj)

            res["block"] = {}
            for T in [int(t) for t in args.tokens.split(",")]:
                x = torch.randn(1, T, H, device = "cuda", dtype = torch.bfloat16) * 0.5
                gy = torch.randn(1, T, H, device = "cuda", dtype = torch.bfloat16)

                def fwd():
                    with torch.no_grad():
                        blk(x)

                def fwdbwd():
                    xi = x.detach().requires_grad_(True)
                    out = blk(xi)
                    out = out[0] if isinstance(out, tuple) else out
                    out.backward(gy)

                for f in (fwd, fwdbwd, copies):
                    for _ in range(3):
                        f()
                if mwt is not None:
                    for k in mwt.MOE_WEIGHT_TRANSPOSE_STATS:
                        mwt.MOE_WEIGHT_TRANSPOSE_STATS[k] = 0
                    fwdbwd()
                    torch.cuda.synchronize()
                st_one = stats()
                samples = {"copies": [], "fwd": [], "fwdbwd": []}
                for _ in range(args.rounds):
                    for name, f in (("copies", copies), ("fwd", fwd), ("fwdbwd", fwdbwd)):
                        samples[name].append(timed(f, args.iters))
                rec = res["block"][str(T)] = {k: {"median_ms": statistics.median(v), "min_ms": min(v), "max_ms": max(v),
                                                  "all": v} for k, v in samples.items()}
                rec["stats_one_fwdbwd"] = st_one
                # fp32 checksum of one fwd output (same input, same weights): arms must agree bit for bit
                with torch.no_grad():
                    y = blk(x)
                    y = y[0] if isinstance(y, tuple) else y
                rec["fwd_sum"] = float(y.float().sum().item())
                rec["fwd_abs_sum"] = float(y.float().abs().sum().item())
                dump()
                from torch.profiler import ProfilerActivity, profile
                with profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    fwdbwd()
                    torch.cuda.synchronize()
                rows = []
                for e in prof.key_averages():
                    dt = getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0) or 0
                    if dt > 0:
                        rows.append([e.key[:140], e.count, round(dt / 1000.0, 3)])
                rows.sort(key = lambda r: -r[2])
                rec["profile_fwdbwd_top"] = rows[:20]
                kern = [r for r in rows if not r[0].startswith(("aten::", "GroupedGemm", "autograd::", "Optimizer",
                                                                 "_TransposeExpertBank"))]
                rec["profile_copy_like_ms"] = round(sum(r[2] for r in kern if "copy" in r[0].lower()
                                                        or "transpose" in r[0].lower()), 3)
                rec["profile_total_ms"] = round(sum(r[2] for r in kern), 3)
                dump()
            del blk, ex
            torch.cuda.empty_cache()

        if "sweep" in sections and mwt is not None and mwt.triton is not None:
            import triton
            E, R, C = dims["num_experts"], H, 2 * dims["moe_intermediate_size"]
            w = torch.randn(E, R, C, device = "cuda", dtype = torch.bfloat16)
            ref = w.transpose(-2, -1).contiguous()
            gb = 2 * w.numel() * w.element_size() / 1e9
            sw = res["sweep"] = {"bytes_gb": gb, "aten_ms": timed(lambda: w.transpose(-2, -1).contiguous(), 10)}
            for br, bc, nw in ((32, 32, 4), (64, 64, 4), (64, 64, 8), (128, 64, 8), (64, 128, 8), (128, 128, 8)):
                out = torch.empty_like(ref)

                def run(br = br, bc = bc, nw = nw, out = out):
                    mwt._transpose_last2_kernel[(triton.cdiv(R, br), triton.cdiv(C, bc), E)](
                        w, out, R, C, w.stride(0), w.stride(1), BLOCK_R = br, BLOCK_C = bc, num_warps = nw)
                try:
                    ms = timed(run, 10)
                    sw[f"{br}x{bc}w{nw}"] = {"ms": ms, "gbps": gb / (ms / 1e3), "equal": bool(torch.equal(out, ref))}
                except Exception as e:  # noqa: BLE001
                    sw[f"{br}x{bc}w{nw}"] = {"error": repr(e)[:300]}
                dump()
            del w, ref
            torch.cuda.empty_cache()

        if "e2e" in sections:
            from peft import LoraConfig, get_peft_model
            from transformers import Qwen3VLMoeTextConfig
            cfg = Qwen3VLMoeTextConfig(num_hidden_layers = args.layers, max_position_embeddings = 32768, **dims)
            half = dims["head_dim"] // 2
            sec = [half - 2 * (half * 5 // 16), half * 5 // 16, half * 5 // 16]  # [24, 20, 20] at head_dim 128
            rope = {"rope_type": "default", "rope_theta": 5000000.0, "mrope_section": sec, "mrope_interleaved": True}
            for attr in ("rope_parameters", "rope_scaling"):
                cur = getattr(cfg, attr, None)
                if isinstance(cur, dict):
                    for k, v in rope.items():
                        cur.setdefault(k, v)
                elif hasattr(cfg, attr) or attr == "rope_scaling":
                    try:
                        setattr(cfg, attr, dict(rope))
                    except Exception:  # noqa: BLE001
                        pass
            cfg._attn_implementation = "sdpa"
            torch.manual_seed(0)
            body = m.Qwen3VLMoeTextModel(cfg)
            for p in body.parameters():
                with torch.no_grad():
                    p.normal_(0, 0.02)
            body = body.to("cuda", torch.bfloat16)
            lm_head = torch.nn.Linear(H, dims["vocab_size"], bias = False).to("cuda", torch.bfloat16)
            with torch.no_grad():
                lm_head.weight.normal_(0, 0.02)
            lm_head.requires_grad_(False)
            # Reentrant, as Unsloth's own checkpointing: the first forward runs without grad, the replay with it.
            # (Non-reentrant torch checkpointing raises CheckpointError on the unsloth_triton path at the base too.)
            body.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": True})
            body.enable_input_require_grads()
            body.config.use_cache = False
            lcfg = LoraConfig(r = 16, lora_alpha = 16, lora_dropout = 0.0, bias = "none",
                              target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
                              target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"])
            torch.manual_seed(1)
            body = get_peft_model(body, lcfg)
            # PEFT inits B = 0: give B small values so the expert LoRA grads of A are non-zero from step 0.
            g = torch.Generator(device = "cuda").manual_seed(2)
            with torch.no_grad():
                for n, p in body.named_parameters():
                    if p.requires_grad and "lora_B" in n:
                        p.copy_(torch.randn(p.shape, device = "cuda", generator = g) * 1e-3)
            body.train()
            params = [p for p in body.parameters() if p.requires_grad]
            res["e2e_cfg"] = {"layers": args.layers, "seq": args.seq, "trainable": sum(p.numel() for p in params),
                              "expert_lora": sum(1 for n, p in body.named_parameters() if p.requires_grad and "experts" in n)}
            opt = torch.optim.AdamW(params, lr = 1e-4)
            g2 = torch.Generator(device = "cuda").manual_seed(3)
            ids = torch.randint(0, dims["vocab_size"], (args.steps + args.warmup, 1, args.seq + 1), device = "cuda",
                                generator = g2)
            losses, gnorms, times, expert_gnorms = [], [], [], []
            if mwt is not None:
                for k in mwt.MOE_WEIGHT_TRANSPOSE_STATS:
                    mwt.MOE_WEIGHT_TRANSPOSE_STATS[k] = 0
            for step in range(args.steps + args.warmup):
                inp, lab = ids[step, :, :-1], ids[step, :, 1:]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                hs = body(input_ids = inp).last_hidden_state
                logits = lm_head(hs).float()
                loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.shape[-1]), lab.reshape(-1))
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(params, 1e9)
                eg = torch.stack([p.grad.float().norm() for n, p in body.named_parameters()
                                  if p.requires_grad and "experts" in n and p.grad is not None]).norm() \
                    if res["e2e_cfg"]["expert_lora"] else torch.zeros(())
                opt.step()
                opt.zero_grad(set_to_none = True)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                del logits, hs
                losses.append(float(loss.item()))
                gnorms.append(float(gn.item()))
                expert_gnorms.append(float(eg.item()))
                if step == 0 and mwt is not None:
                    res["e2e_stats_step0"] = stats()
                if step >= args.warmup:
                    times.append(dt)
                res["e2e"] = {"losses": losses, "grad_norms": gnorms, "expert_lora_grad_norms": expert_gnorms,
                              "step_s": times, "median_step_s": statistics.median(times) if times else None,
                              "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30}
                dump()
            res["e2e_stats"] = stats()
        res["stage"] = "done"
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:3000]
        res["traceback"] = traceback.format_exc()[-5000:]
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
