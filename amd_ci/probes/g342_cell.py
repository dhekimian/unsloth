#!/usr/bin/env python3
"""G342 cell: one Unsloth LoRA training run (Qwen3-0.6B, bf16 16-bit LoRA, bsz 1, gradient checkpointing
"unsloth") per process, at each --seqs length. Observes only: JSON to --out, rewritten at every stage.

Records per step: loss, grad norm, wall time (synchronised). Per length: peak allocated memory. With
--instrument, after the timed steps: one step with torch.nn.functional.scaled_dot_product_attention wrapped
(arguments' contiguity, enable_gqa, grad mode, torch._fused_sdp_choice for those exact arguments) and one
profiled step (attention kernel names), so the backend actually used is observed, not inferred.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--model", default = "unsloth/Qwen3-0.6B")
    ap.add_argument("--seqs", default = "2048,8192,p8192", help = "pN: N tokens packed as 4 segments (reset position_ids)")
    ap.add_argument("--steps", default = "50,12,12", help = "steps per length, same order as --seqs")
    ap.add_argument("--instrument", action = "store_true")
    args = ap.parse_args()
    res: dict = {"argv": sys.argv[1:], "stage": "start", "runs": {}}

    def dump():
        with open(args.out, "w", encoding = "utf-8") as fh:
            json.dump(res, fh, indent = 2, default = str)

    dump()
    try:
        import unsloth  # noqa: F401  (first: sets the ROCm AOTriton env before any SDPA call)
        from unsloth import FastLanguageModel
        import torch
        import torch.nn.functional as F

        res["env"] = {
            "unsloth_file": unsloth.__file__,
            "unsloth_version": getattr(unsloth, "__version__", None),
            "torch": torch.__version__,
            "hip": torch.version.hip,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
            "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None),
            "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"),
            "platform": sys.platform,
        }
        try:
            import unsloth_zoo
            res["env"]["unsloth_zoo_file"] = unsloth_zoo.__file__
        except Exception as e:  # noqa: BLE001
            res["env"]["unsloth_zoo_file"] = repr(e)
        try:
            from unsloth.utils.attention_dispatch import rocm_sdpa_verdict
            res["rocm_sdpa_verdict"] = rocm_sdpa_verdict(0) if torch.version.hip else None
        except Exception as e:  # noqa: BLE001
            res["rocm_sdpa_verdict"] = repr(e)
        res["stage"] = "imported"
        dump()

        seqs = args.seqs.split(",")
        steps = [int(x) for x in args.steps.split(",")]
        model, tok = FastLanguageModel.from_pretrained(
            args.model, max_seq_length = max(int(x.lstrip("p")) for x in seqs), dtype = torch.bfloat16, load_in_4bit = False,
        )
        model = FastLanguageModel.get_peft_model(
            model, r = 16, lora_alpha = 16, lora_dropout = 0.0, bias = "none", random_state = 3407,
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing = "unsloth",
        )
        cfg = model.config
        res["model"] = {"heads": cfg.num_attention_heads, "kv_heads": cfg.num_key_value_heads,
                        "head_dim": getattr(cfg, "head_dim", None), "layers": cfg.num_hidden_layers}
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr = 1e-4)
        model.train()
        vocab = int(cfg.vocab_size)
        res["stage"] = "loaded"
        dump()

        def one_step(ids, pos = None):
            out = model(input_ids = ids, labels = ids, **({} if pos is None else {"position_ids": pos}))
            out.loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1e9)
            opt.step()
            opt.zero_grad(set_to_none = True)
            return out.loss.detach(), gn.detach()

        for spec, n in zip(seqs, steps):
            T = int(spec.lstrip("p"))
            g = torch.Generator().manual_seed(T)
            ids = torch.randint(10, min(vocab, 150000) - 10, (1, T), generator = g).cuda()
            pos = torch.arange(T // 4, device = "cuda").repeat(4)[None] if spec.startswith("p") else None
            rec = res["runs"][spec] = {"steps": n, "loss": [], "grad_norm": [], "step_s": []}
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            for _ in range(n):
                t0 = time.perf_counter()
                loss, gn = one_step(ids, pos)
                torch.cuda.synchronize()
                rec["step_s"].append(time.perf_counter() - t0)
                rec["loss"].append(float(loss))
                rec["grad_norm"].append(float(gn))
            rec["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2**30
            rec["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
            rec["finite"] = all(math.isfinite(x) for x in rec["loss"] + rec["grad_norm"])
            dump()

            # After the timed steps; every arm runs the same extra steps, so later lengths stay comparable.
            if args.instrument:
                calls: dict = {}
                real = F.scaled_dot_product_attention

                def spy(q, k, v, *a, **kw):
                    try:
                        key = json.dumps({
                            "grad_enabled": torch.is_grad_enabled(),
                            "requires_grad": bool(q.requires_grad or k.requires_grad or v.requires_grad),
                            "contig": [q.is_contiguous(), k.is_contiguous(), v.is_contiguous()],
                            "shapes": [list(q.shape), list(k.shape), list(v.shape)],
                            "strides": [list(q.stride()), list(k.stride()), list(v.stride())],
                            "enable_gqa": bool(kw.get("enable_gqa", False)),
                            "is_causal": bool(kw.get("is_causal", False)),
                            "mask": kw.get("attn_mask") is not None,
                        }, sort_keys = True)
                        if key not in calls:
                            try:
                                choice = int(torch._fused_sdp_choice(q, k, v, *a, **kw))
                            except Exception as e:  # noqa: BLE001
                                choice = repr(e)[:200]
                            calls[key] = {"count": 0, "fused_sdp_choice": choice}
                        calls[key]["count"] += 1
                    except Exception as e:  # noqa: BLE001
                        calls.setdefault("spy_error", repr(e))
                    return real(q, k, v, *a, **kw)

                F.scaled_dot_product_attention = spy
                try:
                    one_step(ids, pos)
                    torch.cuda.synchronize()
                finally:
                    F.scaled_dot_product_attention = real
                try:
                    from torch.nn.attention import SDPBackend
                    names = {int(b): b.name for b in SDPBackend}
                except Exception:  # noqa: BLE001
                    names = {}
                res.setdefault("sdpa_calls", {})[spec] = [{**json.loads(k), **v, "backend": names.get(v["fused_sdp_choice"])}
                                     for k, v in calls.items() if k != "spy_error"]
                if "spy_error" in calls:
                    res.setdefault("sdpa_spy_error", {})[spec] = calls["spy_error"]
                dump()
                if spec != seqs[0]:
                    continue
                from torch.profiler import ProfilerActivity, profile
                with profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    one_step(ids, pos)
                    torch.cuda.synchronize()
                rows = []
                for ev in prof.key_averages():
                    k = ev.key
                    low = k.lower()
                    if any(s in low for s in ("attn", "attention", "flash", "bwd_kernel", "softmax", "sdpa")):
                        dt = getattr(ev, "device_time_total", None) or getattr(ev, "cuda_time_total", 0) or 0
                        rows.append([k[:120], ev.count, round(dt / 1000.0, 3)])
                rows.sort(key = lambda r: -r[2])
                res["attention_kernels"] = rows[:25]
                dump()
        res["stage"] = "done"
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:3000]
        res["traceback"] = traceback.format_exc()[-6000:]
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
