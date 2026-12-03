#!/usr/bin/env python3
"""One process: Qwen3-0.6B-Base 16-bit LoRA rank R (argv[2]), GRPO-like cycle on one state.
  1. 4 plain LoRA training steps (AdamW, fixed token batch 4 x 128), losses + grad norms;
  2. for_inference + greedy generate (bs 4, 32 new tokens): skinny kernel calls (decode engages it);
  3. for_training + 4 more steps on the same fixed batch plus a policy-gradient style step on the generated rows.
Skinny kernel calls are counted around every training phase (expected 0: training has q_len > 1).
Prints HEADER / TRAIN / GEN JSON lines, then DONE."""
import json
import sys

ck, R = sys.argv[1], int(sys.argv[2])
import unsloth  # noqa: E402
import unsloth_zoo  # noqa: E402
import torch  # noqa: E402
from unsloth import FastLanguageModel  # noqa: E402
from unsloth.kernels import rocm_skinny_linear as S  # noqa: E402


def emit(tag, obj):
    print(tag + " " + json.dumps(obj), flush = True)


src = open(S.__file__, encoding = "utf-8").read()
emit("HEADER", {"unsloth": unsloth.__file__, "zoo": unsloth_zoo.__file__, "kernel": S.__file__,
                "torch": torch.__version__, "hip": torch.version.hip,
                "arch": torch.cuda.get_device_properties(0).gcnArchName, "gated": "block_r >= 64" in src})
model, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3-0.6B-Base", max_seq_length = 512,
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
dev = torch.device("cuda")
g = torch.Generator().manual_seed(1)
ids = torch.randint(100, 20000, (4, 128), generator = g).to(dev)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr = 1e-4)


def train(phase, n, batch, pg = False):
    c0 = S.STATS["calls"]
    model.train()
    for step in range(n):
        out = model(input_ids = batch, labels = batch)
        loss = out.loss
        if pg:
            logp = torch.log_softmax(out.logits[:, :-1].float(), -1).gather(-1, batch[:, 1:, None]).squeeze(-1)
            loss = -(logp.mean(-1) * torch.tensor([1.0, -0.5, 0.25, -1.0], device = dev)).mean()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1e9).item()
        opt.step()
        opt.zero_grad(set_to_none = True)
        emit("TRAIN", {"R": R, "phase": phase, "step": step, "loss": loss.item(), "loss_hex": float(loss.item()).hex(),
                       "grad_norm": gn, "skinny_calls": S.STATS["calls"] - c0})


train("pre", 4, ids)
FastLanguageModel.for_inference(model)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
prompts = ["Once upon a time in a small village,", "The history of mathematics begins with",
           "Write a detailed guide to growing tomatoes:", "In the year 2150, humanity"]
inp = tok(prompts, return_tensors = "pt", padding = True).to(dev)
c0 = S.STATS["calls"]
gen = model.generate(**inp, max_new_tokens = 32, min_new_tokens = 32, do_sample = False)
emit("GEN", {"R": R, "kernel_calls": S.STATS["calls"] - c0,
             "new_tokens": gen.shape[1] - inp["input_ids"].shape[1],
             "tokens": gen[:, inp["input_ids"].shape[1]:].tolist()})
FastLanguageModel.for_training(model)
train("post", 4, ids)
train("pg_generated", 1, gen, pg = True)
print("DONE", flush = True)
