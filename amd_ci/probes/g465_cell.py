#!/usr/bin/env python3
"""G465 cells (one per process; JSON to --out, rewritten at every stage, nothing parsed from stdout).

  off   Qwen3-0.6B GGUF Q4_K_M, gguf_packed=True, FastLanguageModel.from_pretrained(offload_layers=N) (N=0: no
        offload, the parity reference). LoRA r16, SFT N steps with padded (right-padded) batches, then on a fixed
        batch: eval forward (no_grad), train-mode forward under no_grad (zoo #3209), greedy generate. --ref: the
        N=0 cell's saved logits, compared here.
  grpo  tiny Qwen3 LoRA GRPO without vLLM, long shared prompt, 4 generations, top_entropy_quantile 0.5 (entropy
        needed, zoo #3210): losses, PrefixGrouper layouts built.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback

p = argparse.ArgumentParser()
p.add_argument("--cell", required = True, choices = ("off", "grpo"))
p.add_argument("--out", required = True)
p.add_argument("--offload", type = int, default = 0)
p.add_argument("--steps", type = int, default = 10)
p.add_argument("--ref", default = None)
p.add_argument("--model", default = "unsloth/Qwen3-0.6B-GGUF")
p.add_argument("--gguf", default = "Qwen3-0.6B-Q4_K_M.gguf")
args = p.parse_args()
res: dict = {"cell": args.cell, "argv": sys.argv[1:], "ok": False, "stage": "import"}
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
DOCS = ["the river runs north past the old mill and the green house by the water.",
        "a small cat sleeps on the warm stones while the farmer counts his sheep.",
        "numbers add up: three plus four is seven and seven plus five is twelve."]


def dump():
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok = True)
    with open(args.out, "w", encoding = "utf-8") as fh:
        json.dump(res, fh, indent = 1, default = str)


def stage(n):
    res["stage"] = n
    dump()


def versions():
    import torch, transformers, trl, peft, unsloth, unsloth_zoo
    res["versions"] = dict(torch = torch.__version__, hip = torch.version.hip, transformers = transformers.__version__,
                           trl = trl.__version__, peft = peft.__version__, unsloth = unsloth.__version__,
                           unsloth_zoo = unsloth_zoo.__version__, unsloth_file = unsloth.__file__,
                           zoo_file = unsloth_zoo.__file__, platform = sys.platform)
    if torch.cuda.is_available():
        pr = torch.cuda.get_device_properties(0)
        res["gpu"], res["arch"] = pr.name, getattr(pr, "gcnArchName", None)


def _texts(tok, n = 128):
    import random
    rng = random.Random(0)
    out = []
    for _ in range(n):
        k = rng.randint(3, 12)  # varied lengths: padded batches really carry right padding
        lines = []
        for _ in range(k):
            a, b = rng.randint(10, 99), rng.randint(10, 99)
            lines.append(f"Q: {a} plus {b}? A: {a + b}.")
        out.append(" ".join(lines) + (tok.eos_token or ""))
    return out


def cell_off():
    import torch
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    kw = dict(model_name = args.model, gguf_file = args.gguf, gguf_packed = True, max_seq_length = 256,
              dtype = torch.bfloat16, load_in_4bit = False)
    if args.offload:
        kw["offload_layers"] = args.offload
    t = time.time()
    model, tok = FastLanguageModel.from_pretrained(**kw)
    res["load_s"] = round(time.time() - t, 1)
    try:
        from unsloth_zoo.block_swap import find_decoder_layers
        sw = getattr(find_decoder_layers(model), "_unsloth_block_swap", None)
        res["swap_indices"] = list(getattr(sw, "indices", []) or []) if sw is not None else None
    except Exception as e:  # noqa: BLE001
        res["swap_error"] = repr(e)[:400]
    res["n_packed_linear"] = sum(1 for _, m in model.named_modules() if type(m).__name__ == "UnslothGGUFLinear"
                                 or getattr(m, "_unsloth_gguf_packed_linear", False))
    stage("peft")
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 3407)
    try:
        sw = getattr(find_decoder_layers(model), "_unsloth_block_swap", None)
        res["swap_indices_after_peft"] = list(getattr(sw, "indices", []) or []) if sw is not None else None
    except Exception as e:  # noqa: BLE001
        res["swap_error_peft"] = repr(e)[:400]
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    texts = _texts(tok)
    ds = Dataset.from_dict({"text": texts})
    res["tokenizer_padding_side"] = getattr(tok, "padding_side", None)
    cfg = SFTConfig(dataset_text_field = "text", max_length = 256, per_device_train_batch_size = 2,
                    gradient_accumulation_steps = 2, warmup_steps = 2, max_steps = args.steps, learning_rate = 2e-4,
                    logging_steps = 1, optim = "adamw_torch", weight_decay = 0.0, lr_scheduler_type = "linear",
                    seed = 3407, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"tr_{os.getpid()}"),
                    report_to = "none", save_strategy = "no", bf16 = True, dataset_num_proc = 1, padding_free = False)
    trainer = SFTTrainer(model = model, tokenizer = tok, train_dataset = ds, args = cfg)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    trainer.train()
    res["train_s"] = round(time.time() - t, 1)
    res["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    hist = [h for h in trainer.state.log_history if "loss" in h]
    losses = [float(h["loss"]) for h in hist]
    res["losses"] = losses
    res["grad_norms"] = [h.get("grad_norm") for h in hist]
    res["finite"] = bool(losses) and all(math.isfinite(x) for x in losses)
    k = max(1, len(losses) // 4)
    res["loss_first"], res["loss_last"] = sum(losses[:k]) / k, sum(losses[-k:]) / k
    res["loss_decreased"] = res["loss_last"] < res["loss_first"]
    dev = "cuda"
    tok.padding_side = "right"
    batch = tok(texts[:2], return_tensors = "pt", padding = True, truncation = True, max_length = 64).to(dev)
    stage("eval_forward")
    model.eval()
    with torch.no_grad():
        le = model(**batch).logits.float()
    res["eval_finite"] = bool(torch.isfinite(le).all())
    stage("nograd_train_forward")
    model.train()
    with torch.no_grad():
        lt = model(**batch).logits.float()
    res["nograd_train_finite"] = bool(torch.isfinite(lt).all())
    m = batch["attention_mask"].bool()
    res["nograd_train_vs_eval_max_abs"] = (lt - le)[m].abs().max().item()
    res["eval_logit_absmax"] = le[m].abs().max().item()
    save = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"logits_off{args.offload}.pt")
    torch.save({"eval": le.cpu(), "mask": m.cpu()}, save)
    res["logits_file"] = save
    if args.ref and os.path.isfile(args.ref):
        ref = torch.load(args.ref)
        d = (le.cpu() - ref["eval"])[m.cpu()].abs()
        res["vs_ref_max_abs"], res["vs_ref_mean_abs"] = d.max().item(), d.mean().item()
        res["vs_ref_top1"] = (le.cpu().argmax(-1) == ref["eval"].argmax(-1))[m.cpu()].float().mean().item()
    stage("generate")
    FastLanguageModel.for_inference(model)
    tok.padding_side = "left"
    prompt = tok(["Q: 12 plus 30? A:"], return_tensors = "pt").to(dev)
    with torch.no_grad():
        g = model.generate(**prompt, max_new_tokens = 16, do_sample = False)
    new = g[0, prompt["input_ids"].shape[1]:].tolist()
    res["gen_tokens"] = new
    res["gen_text"] = tok.decode(new, skip_special_tokens = True)[:200]
    res["gen_ok"] = len(new) > 0
    FastLanguageModel.for_training(model)
    res["ok"] = bool(res["finite"] and res["eval_finite"] and res["nograd_train_finite"] and res["gen_ok"])


def cell_grpo():
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    import inspect
    versions()
    calls = {"n": 0, "layouts": 0}
    try:
        import unsloth.utils.prefix_grouper as pg
        orig = pg.build_group_layout

        def spy(*a, **k):
            out = orig(*a, **k)
            calls["n"] += 1
            calls["layouts"] += int(out is not None)
            return out
        pg.build_group_layout = spy
    except Exception as e:  # noqa: BLE001
        res["pg_spy_error"] = repr(e)[:300]
    stage("load")
    model, tok = FastLanguageModel.from_pretrained("trl-internal-testing/tiny-Qwen3ForCausalLM", max_seq_length = 512,
                                                   dtype = torch.bfloat16, load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    long_prompt = " ".join(DOCS * 6)
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": long_prompt + f" question {i}?"}]} for i in range(8)])

    def reward(completions, **kw):
        return [float(len(str(c))) / 10.0 for c in completions]
    kw = dict(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "trainer_grpo"),
              per_device_train_batch_size = 4, num_generations = 4, max_completion_length = 8, max_prompt_length = None,
              max_steps = 2, learning_rate = 5e-5, logging_steps = 1, report_to = "none", bf16 = True, seed = 0,
              save_strategy = "no", temperature = 1.0, use_vllm = False, top_entropy_quantile = 0.5)
    names = set(inspect.signature(GRPOConfig.__init__).parameters)
    res["config_dropped"] = sorted(k for k in kw if k not in names)
    cfg = GRPOConfig(**{k: v for k, v in kw.items() if k in names})
    trainer = GRPOTrainer(model = model, reward_funcs = [reward], args = cfg, train_dataset = ds, processing_class = tok)
    res["trainer_class"] = type(trainer).__name__
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    trainer.train()
    res["train_s"] = round(time.time() - t, 1)
    res["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    res["pg_build_calls"], res["pg_layouts"] = calls["n"], calls["layouts"]
    hist = [h for h in trainer.state.log_history if "loss" in h]
    res["losses"] = [float(h["loss"]) for h in hist]
    res["rewards"] = [h.get("reward") for h in hist]
    res["entropy"] = [h.get("entropy") for h in hist]
    res["finite"] = bool(res["losses"]) and all(math.isfinite(x) for x in res["losses"])
    res["ok"] = res["finite"]


try:
    t0 = time.time()
    import unsloth  # noqa: F401  (first)
    {"off": cell_off, "grpo": cell_grpo}[args.cell]()
    res["stage"] = "done"
    res["total_s"] = round(time.time() - t0, 1)
except BaseException as e:  # noqa: BLE001
    res["ok"] = False
    res["error"] = f"{type(e).__name__}: {e}"[:2000]
    res["traceback"] = traceback.format_exc()[-6000:]
    traceback.print_exc()
finally:
    dump()
