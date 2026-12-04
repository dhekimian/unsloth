"""G564 bf16 MoE arm: FastLanguageModel bf16 (no quantization) LoRA SFT, step times + losses + memory -> --out/result.json."""
import argparse, json, os, sys, time, traceback
os.environ.setdefault("UNSLOTH_DISABLE_AUTO_UPDATES", "1")
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--repo", default="unsloth/Qwen3-30B-A3B")
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=12)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--ga", type=int, default=4)
ap.add_argument("--seq", type=int, default=2048)
ap.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
ap.add_argument("--optim", default="adamw_torch")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
T0 = time.time()
RES = {"name": args.name, "args": vars(args), "env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_")}}


def log(*a):
    print(f"[{args.name} {time.time() - T0:6.0f}s]", *a, flush=True)


def dump():
    json.dump(RES, open(os.path.join(args.out, "result.json"), "w"), indent=1, default=str)


import torch  # noqa: E402
GB = 2**30
try:
    import unsloth
    from unsloth import FastLanguageModel
    import unsloth_zoo, transformers, trl, peft, hashlib
    zd = os.path.dirname(unsloth_zoo.__file__)
    RES["versions"] = {"unsloth_file": unsloth.__file__, "zoo_file": unsloth_zoo.__file__, "torch": torch.__version__,
                       "transformers": transformers.__version__, "trl": trl.__version__, "peft": peft.__version__,
                       "moe_utils_sha": hashlib.sha256(open(f"{zd}/temporary_patches/moe_utils.py", "rb").read()).hexdigest()[:16]}
    from unsloth_zoo.temporary_patches import moe_utils as mu
    RES["rocm_table"] = {str(k): v for k, v in mu._TRITON_GROUPED_MM_AUTO_ROWS_ROCM.items()}
    log("VERSIONS", RES["versions"], RES["rocm_table"])
    dump()
    t = time.time()
    model, tok = FastLanguageModel.from_pretrained(args.repo, max_seq_length=args.seq, load_in_4bit=False, load_in_8bit=False,
                                                   dtype=torch.bfloat16)
    RES["load_s"] = round(time.time() - t, 1)
    RES["mem_after_load_gb"] = round(torch.cuda.memory_allocated() / GB, 2)
    log("LOADED", RES["load_s"], RES["mem_after_load_gb"])
    model = FastLanguageModel.get_peft_model(model, r=args.r, lora_alpha=args.r, lora_dropout=0, bias="none", random_state=3407,
                                             target_modules=args.targets.split(","), use_gradient_checkpointing="unsloth")
    RES["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lk = {}
    for n, p in model.named_parameters():
        if p.requires_grad:
            k = n.split(".lora_")[0].split(".")[-1]
            lk[k] = lk.get(k, 0) + p.numel()
    RES["lora_by_module"] = lk
    log("TRAINABLE", RES["trainable_params"], lk)
    dump()
    from datasets import Dataset
    rows = [json.loads(l) for l in open(args.data)]
    role = {"human": "user", "gpt": "assistant", "system": "system"}
    texts = [tok.apply_chat_template([{"role": role.get(m["from"], "user"), "content": m["value"]} for m in r["conversations"]],
                                     tokenize=False) for r in rows]
    ds = Dataset.from_dict({"text": texts})
    from trl import SFTConfig, SFTTrainer
    from transformers import TrainerCallback
    STEP = {"t": []}

    class CB(TrainerCallback):
        def on_step_begin(self, a, s, c, **k):
            torch.cuda.synchronize(); STEP["t0"] = time.time()

        def on_step_end(self, a, s, c, **k):
            torch.cuda.synchronize(); dt = time.time() - STEP["t0"]; STEP["t"].append(round(dt, 3))
            log("STEP", s.global_step, f"{dt:.2f}s")

    cfg = SFTConfig(output_dir=os.path.join(args.out, "trainer"), dataset_text_field="text", max_length=args.seq,
                    per_device_train_batch_size=1, gradient_accumulation_steps=args.ga, warmup_steps=3, max_steps=args.steps,
                    learning_rate=2e-4, logging_steps=1, optim=args.optim, weight_decay=0.001, lr_scheduler_type="linear",
                    seed=3407, report_to="none", dataset_num_proc=1, save_strategy="no", bf16=True)
    trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=ds, args=cfg, callbacks=[CB()])
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    trainer.train()
    RES["train_s"] = round(time.time() - t, 1)
    RES["losses"] = [round(h["loss"], 4) for h in trainer.state.log_history if "loss" in h]
    RES["grad_norms"] = [round(float(h["grad_norm"]), 4) for h in trainer.state.log_history if "grad_norm" in h]
    RES["step_s"] = STEP["t"]
    st = sorted(STEP["t"][3:]) or sorted(STEP["t"])
    RES["step_median_s"] = st[len(st) // 2] if st else None
    RES["step_p10_p90"] = [st[int(0.1 * (len(st) - 1))], st[int(0.9 * (len(st) - 1))]] if st else None
    RES["train_peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / GB, 2)
    RES["train_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / GB, 2)
    try:
        from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
        RES["generic_calls"] = dict(mg.GENERIC_CALLS)
    except Exception as e:
        RES["generic_calls"] = repr(e)
    RES["status"] = "OK"
    log("TRAINED", RES["step_median_s"], RES["losses"], RES["train_peak_alloc_gb"])
except Exception as e:
    RES["status"] = "FAIL"; RES["error"] = f"{type(e).__name__}: {e}"[:3000]; RES["traceback"] = traceback.format_exc()[-6000:]
    traceback.print_exc()
RES["wall_s"] = round(time.time() - T0, 1)
dump()
