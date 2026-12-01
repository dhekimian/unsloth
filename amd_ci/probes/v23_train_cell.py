#!/usr/bin/env python3
"""Qwen3-0.6B bf16 LoRA steps at one state; per-step wall time, losses, fast-launch engagement.
argv: OUT MODEL_DIR [steps bs seq]. Observes only."""
import json, os, statistics, sys, time

out_path, model_dir = sys.argv[1], sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 30
bs = int(sys.argv[4]) if len(sys.argv) > 4 else 1
seq = int(sys.argv[5]) if len(sys.argv) > 5 else 512
res = {"steps": steps, "bs": bs, "seq": seq, "fast_env": os.environ.get("UNSLOTH_TRITON_FAST_LAUNCH")}


def dump():
    open(out_path, "w", encoding = "utf-8").write(json.dumps(res, indent = 2))


try:
    from unsloth import FastLanguageModel
    import torch
    from unsloth.kernels import triton_launch

    res["fast_enabled"] = bool(triton_launch._ENABLED)

    class Counting(dict):
        hits = 0

        def get(self, key, default = None):
            v = super().get(key, default)
            if v is not None:
                Counting.hits += 1
            return v

    triton_launch._CACHE = Counting()
    model, tok = FastLanguageModel.from_pretrained(model_dir, max_seq_length = seq, dtype = torch.bfloat16,
                                                   load_in_4bit = False, local_files_only = True)
    model = FastLanguageModel.get_peft_model(
        model, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none", random_state = 3407,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing = "unsloth")
    g = torch.Generator().manual_seed(0)
    data = torch.randint(100, 30000, (steps, bs, seq), generator = g)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-4)
    model.train()
    times, losses = [], []
    for i in range(steps):
        x = data[i].to("cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        loss = model(input_ids = x, labels = x).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        losses.append(float(loss.detach()))
    warm = times[10:] if steps > 15 else times[steps // 2:]
    res.update(step_times_s = [round(t, 5) for t in times], median_step_s = statistics.median(warm),
               losses = losses, cache_entries = len(triton_launch._CACHE), cache_hits = Counting.hits,
               peak_alloc_gib = torch.cuda.max_memory_allocated() / 2**30)
except Exception as e:  # noqa: BLE001
    import traceback
    res["error"] = f"{type(e).__name__}: {e}"
    res["traceback"] = traceback.format_exc()[-4000:]
dump()
