#!/usr/bin/env python3
"""One process: Unsloth 4-bit decode throughput, Qwen3-1.7B bnb-4bit + LoRA r16 (nonzero B), greedy, 256 new
tokens, batch 4 / 8 / 16, 3 timed generates each. Prints HEADER / GEN JSON lines, then DONE."""
import json
import statistics
import sys
import time

ck, model_name = sys.argv[1], sys.argv[2]
import unsloth  # noqa: E402
import unsloth_zoo  # noqa: E402
import torch  # noqa: E402
import bitsandbytes as bnb  # noqa: E402
from unsloth import FastLanguageModel  # noqa: E402
from unsloth.kernels import utils as U  # noqa: E402


def emit(tag, obj):
    print(tag + " " + json.dumps(obj), flush = True)


BNB_CALLS = [0]
_mm4 = U.bnb.matmul_4bit


def _counted(*a, **k):
    BNB_CALLS[0] += 1
    return _mm4(*a, **k)


U.bnb.matmul_4bit = _counted


def calls():
    return getattr(U, "ROCM_NF4_ROWS_STATS", {}).get("calls", 0) + BNB_CALLS[0]


emit("HEADER", {"unsloth": unsloth.__file__, "zoo": unsloth_zoo.__file__, "torch": torch.__version__,
                "hip": torch.version.hip, "arch": torch.cuda.get_device_properties(0).gcnArchName,
                "bnb": bnb.__file__, "bnb_version": getattr(bnb, "__version__", "?"),
                "bnb_shim": bool(getattr(bnb, "__unsloth_shim__", False)),
                "rocm_nf4_rows": getattr(U, "_ROCM_NF4_ROWS", None), "bnb_rocm_archs": getattr(U, "_BNB_GEMM_4BIT_ROCM_ARCHS", None), "model": model_name})
dev = torch.device("cuda")
model, tok = FastLanguageModel.from_pretrained(model_name, max_seq_length = 1024, load_in_4bit = True,
                                               dtype = torch.bfloat16)
model = FastLanguageModel.get_peft_model(
    model, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none", random_state = 3407,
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
for bs in (4, 8, 16):
    prompts = (base_prompts * 2)[:bs]
    inp = tok(prompts, return_tensors = "pt", padding = True).to(dev)
    c0 = calls()
    for _ in range(2):
        model.generate(**inp, max_new_tokens = 32, min_new_tokens = 32, do_sample = False)
    times, ntok, toks = [], None, None
    for _ in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(**inp, max_new_tokens = 256, min_new_tokens = 256, do_sample = False)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        ntok = out.shape[1] - inp["input_ids"].shape[1]
        toks = out[:, inp["input_ids"].shape[1]:].tolist()
    med = statistics.median(times)
    emit("GEN", {"bs": bs, "new_tokens": ntok, "times": times, "tok_s": bs * ntok / med,
                 "ms_per_step": med / ntok * 1000, "rows_calls": calls() - c0, "tokens": toks,
                 "peak_gb": torch.cuda.max_memory_allocated() / 2**30})
print("DONE", flush = True)
