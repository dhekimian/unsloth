# G389 (AMD CI overlay copy of scripts/g389/train_gguf.py, Windows-safe): gguf_packed LoRA finetune smoke with evidence JSON.
# load (gguf_packed=True) -> LoRA -> SFTTrainer N steps -> loss / NaN check -> adapter save -> reload parity.
# Works single process and under torchrun (DDP / FSDP2 chosen by the caller's env).
# usage: python train_gguf.py --model <repo or dir> --gguf <file> --out out.json [--dtype fp16|bf16|auto]
#        [--steps 30] [--compile 0|1] [--seq 256] [--bs 2] [--ga 2] [--lr 2e-4] [--no-reload]
import argparse, json, os, sys, time, math
p = argparse.ArgumentParser()
p.add_argument("--model", required = True)
p.add_argument("--gguf", required = True)
p.add_argument("--out", required = True)
p.add_argument("--dtype", default = "auto")
p.add_argument("--steps", type = int, default = 30)
p.add_argument("--compile", type = int, default = 1)
p.add_argument("--seq", type = int, default = 256)
p.add_argument("--bs", type = int, default = 2)
p.add_argument("--ga", type = int, default = 2)
p.add_argument("--lr", type = float, default = 2e-4)
p.add_argument("--r", type = int, default = 16)
p.add_argument("--n-samples", type = int, default = 256)
p.add_argument("--no-reload", action = "store_true")
p.add_argument("--device-map", default = None)
p.add_argument("--gc", default = "unsloth")
p.add_argument("--padding-free", default = "auto", choices = ("auto", "0", "1"),
               help = "auto: unset (Unsloth auto-enables padding-free, whose packed rows run blocks uncompiled); 0: padded batches, compiled blocks")
args = p.parse_args()
if not args.compile:
    os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"
RANK = int(os.environ.get("RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
res = {"argv": sys.argv[1:], "rank": RANK, "world": WORLD, "ok": False, "stage": "import"}
def dump():
    out = args.out if WORLD == 1 else args.out.replace(".json", f".rank{RANK}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok = True)
    with open(out, "w", encoding = "utf-8") as f: json.dump(res, f, indent = 1, default = str)
def log(*a):
    print(f"[g389 r{RANK}]", *a, flush = True)
try:
    t0 = time.time()
    from unsloth import FastLanguageModel
    import torch, unsloth, unsloth_zoo, transformers, trl, peft
    res["versions"] = dict(torch = torch.__version__, transformers = transformers.__version__, trl = trl.__version__,
                           peft = peft.__version__, unsloth = unsloth.__version__, unsloth_zoo = unsloth_zoo.__version__,
                           unsloth_file = unsloth.__file__, zoo_file = unsloth_zoo.__file__)
    if torch.cuda.is_available():
        dev = torch.cuda.current_device()
        res["gpu"] = torch.cuda.get_device_name(dev); res["cap"] = torch.cuda.get_device_capability(dev)
        res["n_gpu_visible"] = torch.cuda.device_count()
    import torch._dynamo.utils as dyn_utils
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "auto": None, "fp32": torch.float32}[args.dtype]
    res["stage"] = "load"
    kw = dict(model_name = args.model, gguf_file = args.gguf, gguf_packed = True, max_seq_length = args.seq,
              dtype = dtype, load_in_4bit = False)
    if args.device_map: kw["device_map"] = args.device_map
    t1 = time.time()
    model, tok = FastLanguageModel.from_pretrained(**kw)
    res["load_s"] = round(time.time() - t1, 1)
    res["model_dtype"] = str(model.dtype)
    census = getattr(model, "_unsloth_gguf_packed_census", None)
    if census is not None:
        res["census"] = {k: v for k, v in census.items() if k != "dequantized"}
    # which ggml types are packed on the modules
    types = {}
    for n, m in model.named_modules():
        t = getattr(m, "ggml_type", None)
        if t is None:
            for attr in ("weight",):
                w = getattr(m, attr, None)
                t = getattr(w, "ggml_type", None) if w is not None else None
        if t is not None:
            types[str(t)] = types.get(str(t), 0) + 1
    res["ggml_types_on_modules"] = types
    # engagement: packed GGUF linears present, which kernel namespace serves them
    try:
        from unsloth.models import gguf_packed as _gp
        res["gguf_ops"] = _gp.gguf_ops().name
        res["n_packed_linear"] = sum(1 for _, m in model.named_modules() if getattr(m, "_unsloth_gguf_packed_linear", False))
    except Exception as e:
        res["gguf_ops_error"] = repr(e)[:500]
    try:
        import unsloth_zoo.gguf_kernels.ops as _zops
        res["zoo_has_triton"] = bool(getattr(_zops, "_HAS_TRITON", None))
        res["zoo_traced"] = bool(getattr(_zops, "_TRACED", None))
    except Exception as e:
        res["zoo_ops_error"] = repr(e)[:500]
    res["UNSLOTH_COMPILE_DISABLE"] = os.environ.get("UNSLOTH_COMPILE_DISABLE")
    res["platform"] = sys.platform
    res["hip"] = getattr(torch.version, "hip", None)
    try:
        import triton; res["triton"] = getattr(triton, "__version__", "?")
    except Exception as e:
        res["triton"] = "import failed: " + repr(e)[:200]
    if torch.cuda.is_available():
        res["mem_after_load_gb"] = round(torch.cuda.memory_allocated() / 2**30, 3)
        res["hf_device_map"] = sorted(set(str(v) for v in (getattr(model, "hf_device_map", None) or {}).values()))
    res["graph_breaks_load"] = sum(dict(dyn_utils.counters.get("graph_break", {})).values())
    res["stage"] = "peft"
    model = FastLanguageModel.get_peft_model(
        model, r = args.r, lora_alpha = args.r, lora_dropout = 0, bias = "none",
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing = args.gc if args.gc != "none" else False, random_state = 3407,
    )
    from datasets import Dataset
    import random
    rng = random.Random(0)
    texts = []
    for i in range(args.n_samples):
        lines = []
        for _ in range(12):
            a, b = rng.randint(10, 99), rng.randint(10, 99)
            lines.append(f"Q: {a} plus {b}? A: {a + b}. Reverse of {a}{b} is {str(a)[::-1]}{str(b)[::-1]}.")
        texts.append(" ".join(lines) + (tok.eos_token or ""))
    ds = Dataset.from_dict({"text": texts})
    # fixed eval batch for reload parity
    eval_ids = tok(texts[:2], return_tensors = "pt", padding = True, truncation = True, max_length = 64).input_ids
    from trl import SFTTrainer, SFTConfig
    use_bf16 = model.dtype == torch.bfloat16
    cfg = SFTConfig(
        dataset_text_field = "text", max_length = args.seq, per_device_train_batch_size = args.bs,
        gradient_accumulation_steps = args.ga, warmup_steps = 3, max_steps = args.steps, learning_rate = args.lr,
        logging_steps = 1, optim = "adamw_torch", weight_decay = 0.0, lr_scheduler_type = "linear", seed = 3407,
        output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{os.getpid()}"),
        report_to = "none", save_strategy = "no", fp16 = (model.dtype == torch.float16), bf16 = use_bf16,
        dataset_num_proc = 1,
        **({} if args.padding_free == "auto" else {"padding_free": args.padding_free == "1"}),
    )
    trainer = SFTTrainer(model = model, tokenizer = tok, train_dataset = ds, args = cfg)
    res["padding_free_arg"] = args.padding_free
    res["stage"] = "train"
    dyn_utils.counters.clear()
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    t2 = time.time()
    stats = trainer.train()
    res["train_s"] = round(time.time() - t2, 1)
    res["padding_free_effective"] = getattr(trainer.args, "padding_free", None)
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    gnorms = [h.get("grad_norm") for h in trainer.state.log_history if "loss" in h]
    res["losses"] = losses; res["grad_norms"] = gnorms
    res["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None
    res["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 3) if torch.cuda.is_available() else None
    gb = dict(dyn_utils.counters.get("graph_break", {}))
    res["graph_breaks_total"] = sum(gb.values()); res["graph_break_reasons"] = {k[:300]: v for k, v in gb.items()}
    res["dynamo_stats"] = {k: {str(kk)[:300]: vv for kk, vv in dict(v).items()} for k, v in dyn_utils.counters.items()
                           if k in ("stats", "recompiles", "frames", "inductor", "unimplemented", "aot_autograd")}
    res["dynamo_unique_graphs"] = dict(dyn_utils.counters.get("stats", {})).get("unique_graphs", 0)
    finite = all(l is not None and math.isfinite(l) for l in losses) and all(g is None or math.isfinite(g) for g in gnorms)
    k = max(1, len(losses) // 5)
    first, last = sum(losses[:k]) / k, sum(losses[-k:]) / k
    res.update(finite = finite, loss_first = first, loss_last = last, loss_decreased = last < first)
    log("losses", [round(x, 4) for x in losses])
    log("graph_breaks", res["graph_breaks_total"], "peak_alloc", res["peak_alloc_gb"])
    if not args.no_reload and RANK == 0:
        res["stage"] = "save"
        model.eval()
        dev = next(p for p in model.parameters()).device
        if hasattr(model, "for_inference") or True:
            pass
        with torch.no_grad():
            want = model(input_ids = eval_ids.to("cuda" if torch.cuda.is_available() else "cpu")).logits.float().cpu()
        sd = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"lora_{os.getpid()}")
        model.save_pretrained(sd)
        res["saved_files"] = sorted(os.listdir(sd))
        del trainer
        if WORLD == 1:
            del model
            import gc; gc.collect(); torch.cuda.empty_cache()
            res["stage"] = "reload"
            base, _ = FastLanguageModel.from_pretrained(**kw)
            from peft import PeftModel
            rl = PeftModel.from_pretrained(base, sd).eval()
            with torch.no_grad():
                got = rl(input_ids = eval_ids.to("cuda" if torch.cuda.is_available() else "cpu")).logits.float().cpu()
            res["reload_max_abs_diff"] = (got - want).abs().max().item()
            res["reload_mean_abs_diff"] = (got - want).abs().mean().item()
            res["reload_ref_absmax"] = want.abs().max().item()
            res["reload_top1_agree"] = (got.argmax(-1) == want.argmax(-1)).float().mean().item()
            # LoRA effect size: the same reloaded model with the adapter disabled. A reload that dropped the adapter
            # would differ from the trained logits by this much; a correct one by kernel noise only.
            with torch.no_grad(), rl.disable_adapter():
                nolora = rl(input_ids = eval_ids.to("cuda" if torch.cuda.is_available() else "cpu")).logits.float().cpu()
            res["lora_effect_mean_abs"] = (nolora - want).abs().mean().item()
            res["lora_effect_max_abs"] = (nolora - want).abs().max().item()
            res["reload_ok"] = (bool(torch.isfinite(got).all()) and res["reload_top1_agree"] >= 0.98
                                and res["reload_mean_abs_diff"] <= 0.1 * res["lora_effect_mean_abs"])
            log("reload diff", res["reload_max_abs_diff"], "mean", res["reload_mean_abs_diff"], "top1", res["reload_top1_agree"],
                "lora effect mean", res["lora_effect_mean_abs"], "scale", res["reload_ref_absmax"])
    res["stage"] = "done"
    res["ok"] = bool(finite and res["loss_decreased"] and (args.no_reload or RANK != 0 or WORLD > 1 or res.get("reload_ok")))
    res["total_s"] = round(time.time() - t0, 1)
except BaseException as e:
    import traceback
    res["error"] = repr(e)[:2000]; res["traceback"] = traceback.format_exc()[-6000:]
    traceback.print_exc()
finally:
    dump()
    log("RESULT", json.dumps({k: res.get(k) for k in ("ok", "stage", "gpu", "model_dtype", "loss_first", "loss_last", "finite", "graph_breaks_total", "reload_max_abs_diff", "peak_alloc_gb", "train_s", "error")}))
