#!/usr/bin/env python3
"""One process: `edge` = #19228 edge cases at LoRA rank 64 / 16 on the tree's kernel; else Unsloth generate
decode throughput, Qwen3-0.6B-Base 16-bit LoRA rank R (nonzero B), greedy, 256 new tokens, batch 4 / 8.
Prints HEADER / EDGE / GEN JSON lines."""
import json
import os
import statistics
import sys
import time

ck, mode = sys.argv[1], sys.argv[2]
import unsloth  # noqa: E402
import unsloth_zoo  # noqa: E402
import torch  # noqa: E402
from unsloth.kernels import rocm_skinny_linear as S  # noqa: E402
from unsloth.models import _decode_graphs as DG  # noqa: E402


def emit(tag, obj):
    print(tag + " " + json.dumps(obj), flush = True)


src = open(S.__file__, encoding = "utf-8").read()
emit("HEADER", {"unsloth": unsloth.__file__, "unsloth_version": getattr(unsloth, "__version__", "?"),
                "zoo": unsloth_zoo.__file__, "zoo_version": getattr(unsloth_zoo, "__version__", "?"),
                "kernel": S.__file__, "torch": torch.__version__, "hip": torch.version.hip,
                "arch": torch.cuda.get_device_properties(0).gcnArchName,
                "gated": "block_r >= 64" in src, "graphs_enabled": bool(DG.enabled()) if hasattr(DG, "enabled") else None})
dev = torch.device("cuda")
if mode == "edge":
    for R in (64, 16):
        for dt in (torch.bfloat16, torch.float16):
            N, K = 100, 512
            X = torch.ones(4, K, dtype = dt, device = dev)
            A = torch.zeros(R, K, dtype = dt, device = dev)
            B = torch.zeros(N, R, dtype = dt, device = dev)
            B[:, 0] = 1
            W = torch.zeros(N, K, dtype = dt, device = dev)
            W[:, : K // 2], W[:, K // 2 :] = 2**15, -(2**15)
            A[0, 0] = 2**-8
            y1 = S.skinny_linear(X, W, A, B, 1.0).float()
            W.zero_()
            W[:, 0] = 1
            A[0, : K // 2], A[0, K // 2 :] = 2, -2
            y2 = S.skinny_linear(X, W, A, B, 2.0**120).float()
            emit("EDGE", {"R": R, "dtype": str(dt), "split": S.pick_config(N, K)[3],
                          "cancel_ok": bool((y1 == 2**-8).all()), "overflow_ok": bool((y2 == 1).all()),
                          "overflow_nan": int(torch.isnan(y2).sum())})
    print("DONE", flush = True)
    sys.exit(0)

R = int(mode)
from unsloth import FastLanguageModel  # noqa: E402

model, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3-0.6B-Base", max_seq_length = 1024,
                                               load_in_4bit = False, dtype = torch.bfloat16)
model = FastLanguageModel.get_peft_model(
    model, r = R, lora_alpha = R, lora_dropout = 0, bias = "none", random_state = 3407,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing = "unsloth")
torch.manual_seed(0)
with torch.no_grad():
    for n, p in model.named_parameters():
        if "lora_B" in n:
            p.normal_(0, 0.01)
FastLanguageModel.for_inference(model)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
base_prompts = ["Once upon a time in a small village,", "The history of mathematics begins with",
                "Write a detailed guide to growing tomatoes:", "In the year 2150, humanity",
                "The best way to learn a new language is", "Here is a recipe for bread:",
                "The theory of relativity states that", "A long poem about the sea:"]
for bs in (4, 8):
    inp = tok(base_prompts[:bs], return_tensors = "pt", padding = True).to(dev)
    c0 = S.STATS["calls"]
    for _ in range(2):
        model.generate(**inp, max_new_tokens = 32, min_new_tokens = 32, do_sample = False)
    times, ntok, first = [], None, None
    for _ in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(**inp, max_new_tokens = 256, min_new_tokens = 256, do_sample = False)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        ntok = out.shape[1] - inp["input_ids"].shape[1]
        first = out[0, inp["input_ids"].shape[1]:][:24].tolist()
    med = statistics.median(times)
    emit("GEN", {"R": R, "bs": bs, "new_tokens": ntok, "times": times, "tok_s": bs * ntok / med,
                 "ms_per_token": med / ntok * 1000, "kernel_calls": S.STATS["calls"] - c0, "first_tokens": first,
                 "peak_gb": torch.cuda.max_memory_allocated() / 2**30})
print("DONE", flush = True)
