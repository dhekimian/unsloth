"""G558 arm: real Qwen3.8-Flash-Next GGUF LoRA SFT the way a user calls it.

load (dense call = no gguf_packed, or gguf_packed=True) -> table / census report -> LoRA -> N SFT steps (TRL SFTTrainer)
-> table gather micro-benchmark -> reference logits + greedy generate -> adapter save -> save_pretrained_gguf(lora).
Writes <out>/result.json after every phase.
"""
import argparse, contextlib, gc, hashlib, io, json, os, sys, threading, time, traceback

os.environ.setdefault("UNSLOTH_DISABLE_AUTO_UPDATES", "1")
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--mode", choices=["dense", "packed"], required=True)
ap.add_argument("--repo", default="unsloth/Qwen3.8-Flash-Next-GGUF")
ap.add_argument("--gguf-file", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--bs", type=int, default=1)
ap.add_argument("--ga", type=int, default=4)
ap.add_argument("--seq", type=int, default=2048)
ap.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,out_proj")
ap.add_argument("--no-export", action="store_true")
ap.add_argument("--no-save", action="store_true")
ap.add_argument("--no-gen", action="store_true")
ap.add_argument("--optim", default="adamw_8bit")
ap.add_argument("--gen-repeat", type=int, default=1, help="generate this many times (the first may compile)")
ap.add_argument("--ppl-file", default="", help="llama-perplexity recipe on this text: base (adapter off) and LoRA")
ap.add_argument("--ppl-chunks", type=int, default=8)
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


def _nvml_proc_used():
    import ctypes
    try:
        nv = ctypes.CDLL("libnvidia-ml.so.1")
        nv.nvmlInit_v2()
        h = ctypes.c_void_p()
        if nv.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)) != 0:
            return 0

        class Info(ctypes.Structure):
            _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong), ("gi", ctypes.c_uint), ("ci", ctypes.c_uint)]

        n = ctypes.c_uint(64)
        arr = (Info * 64)()
        if nv.nvmlDeviceGetComputeRunningProcesses_v3(h, ctypes.byref(n), arr) != 0:
            return 0
        return sum(arr[i].used for i in range(n.value) if arr[i].pid == os.getpid())
    except Exception:
        return 0


def _rss():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    return 0


def _host_used():
    m = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":")
            m[k] = int(v.split()[0]) * 1024
    return m["MemTotal"] - m["MemAvailable"]


PEAK = {"nvml": 0, "rss": 0, "host_used": 0}


def _sampler():
    while True:
        PEAK["nvml"] = max(PEAK["nvml"], _nvml_proc_used())
        PEAK["rss"] = max(PEAK["rss"], _rss())
        PEAK["host_used"] = max(PEAK["host_used"], _host_used())
        time.sleep(0.1)


def mem(tag):
    torch.cuda.synchronize()
    m = {"alloc_gb": round(torch.cuda.memory_allocated() / GB, 2), "max_alloc_gb": round(torch.cuda.max_memory_allocated() / GB, 2),
         "max_reserved_gb": round(torch.cuda.max_memory_reserved() / GB, 2), "nvml_peak_gb": round(PEAK["nvml"] / GB, 2),
         "rss_gb": round(_rss() / GB, 2), "rss_peak_gb": round(PEAK["rss"] / GB, 2), "host_used_peak_gb": round(PEAK["host_used"] / GB, 2)}
    RES.setdefault("mem", {})[tag] = m
    log("MEM", tag, m)
    return m


class Tee(io.TextIOBase):
    def __init__(self, real):
        self.real, self.buf = real, io.StringIO()

    def write(self, s):
        self.real.write(s); self.buf.write(s); return len(s)

    def flush(self):
        self.real.flush()


try:
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import unsloth_zoo, transformers, trl, peft

    def _sha(mod_file):
        try:
            return hashlib.sha256(open(mod_file, "rb").read()).hexdigest()[:16]
        except Exception as e:
            return repr(e)

    ud, zd = os.path.dirname(unsloth.__file__), os.path.dirname(unsloth_zoo.__file__)
    RES["versions"] = {"unsloth_file": unsloth.__file__, "unsloth": getattr(unsloth, "__version__", "?"), "zoo_file": unsloth_zoo.__file__,
                       "zoo": getattr(unsloth_zoo, "__version__", "?"), "torch": torch.__version__, "transformers": transformers.__version__,
                       "trl": trl.__version__, "peft": peft.__version__, "gpu": torch.cuda.get_device_name(),
                       "sha": {"gguf_packed.py": _sha(f"{ud}/models/gguf_packed.py"), "loader.py": _sha(f"{ud}/models/loader.py"),
                               "zoo/compiler.py": _sha(f"{zd}/compiler.py"), "zoo/frozen_table_store.py": _sha(f"{zd}/frozen_table_store.py")}}
    log("VERSIONS", RES["versions"])
    torch.cuda.init(); torch.zeros(1, device="cuda"); torch.cuda.synchronize()
    threading.Thread(target=_sampler, daemon=True).start()
    dump()

    # ------------------------------------------------------------------ load (the user's call)
    kw = dict(gguf_file=args.gguf_file, max_seq_length=args.seq)
    if args.mode == "packed":
        kw["gguf_packed"] = True
    tee = Tee(sys.stdout)
    t = time.time()
    with contextlib.redirect_stdout(tee):
        model, tok = FastLanguageModel.from_pretrained(args.repo, **kw)
    RES["load_s"] = round(time.time() - t, 1)
    out = tee.buf.getvalue()
    RES["load_notes"] = [l for l in out.splitlines() if ("16bit" in l or "16-bit" in l or "gguf_packed" in l or "load_in_4bit" in l)][:20]
    log("LOADED", RES["load_s"], "s; notes:", RES["load_notes"])
    mem("after_load")
    RES["model_type"] = getattr(model.config, "model_type", None)
    RES["census"] = getattr(model, "_unsloth_gguf_packed_census", None)
    try:
        from unsloth_zoo.frozen_table_store import iter_frozen_table_modules
        tabs = []
        for name, m in iter_frozen_table_modules(model):
            s = getattr(m, "store", None) or getattr(m, "_store", None)
            d = {"name": name, "repr": repr(s)[:400] if s is not None else repr(m)[:400]}
            for a in ("mode", "reader", "nbytes", "num_rows", "pread_threads"):
                if s is not None and hasattr(s, a):
                    d[a] = getattr(s, a)
            tabs.append(d)
        RES["tables"] = tabs
        log("TABLES", tabs)
    except Exception as e:
        RES["tables_error"] = repr(e)
    dump()

    # ------------------------------------------------------------------ LoRA
    model = FastLanguageModel.get_peft_model(
        model, r=args.r, lora_alpha=args.r, lora_dropout=0, bias="none", random_state=3407,
        target_modules=args.targets.split(","), use_gradient_checkpointing="unsloth")
    ntr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    RES["trainable_params"] = ntr
    lora_kinds = {}
    for n, p in model.named_parameters():
        if p.requires_grad:
            k = n.split(".lora_")[0].split(".")[-1]
            lora_kinds[k] = lora_kinds.get(k, 0) + p.numel()
    RES["lora_by_module"] = lora_kinds
    log("TRAINABLE", ntr, lora_kinds)
    mem("after_peft")
    dump()

    # ------------------------------------------------------------------ data
    from datasets import Dataset
    rows = [json.loads(l) for l in open(args.data)]
    role = {"human": "user", "gpt": "assistant", "system": "system", "user": "user", "assistant": "assistant"}
    texts = []
    for r in rows:
        conv = [{"role": role.get(m.get("from", m.get("role")), "user"), "content": m.get("value", m.get("content"))} for m in r["conversations"]]
        texts.append(tok.apply_chat_template(conv, tokenize=False))
    RES["chat_template_sample"] = texts[0][:600]
    ds = Dataset.from_dict({"text": texts})

    from trl import SFTConfig, SFTTrainer
    from transformers import TrainerCallback
    try:
        from unsloth_zoo.frozen_table_store import FROZEN_TABLE_STATS
    except Exception:
        FROZEN_TABLE_STATS = {}
    STEP = {"t": [], "tab": []}

    class CB(TrainerCallback):
        def on_step_begin(self, a, s, c, **k):
            torch.cuda.synchronize(); STEP["t0"] = time.time(); STEP["s0"] = dict(FROZEN_TABLE_STATS)

        def on_step_end(self, a, s, c, **k):
            torch.cuda.synchronize(); dt = time.time() - STEP["t0"]
            STEP["t"].append(round(dt, 3))
            STEP["tab"].append({k2: FROZEN_TABLE_STATS.get(k2, 0) - STEP["s0"].get(k2, 0) for k2 in FROZEN_TABLE_STATS})
            if s.global_step <= 2 or s.global_step % 5 == 0:
                log("STEP", s.global_step, f"{dt:.2f}s", STEP["tab"][-1])

    cfg = SFTConfig(output_dir=os.path.join(args.out, "trainer"), dataset_text_field="text", max_length=args.seq,
                    per_device_train_batch_size=args.bs, gradient_accumulation_steps=args.ga, warmup_steps=5,
                    max_steps=args.steps, learning_rate=2e-4, logging_steps=1, optim=args.optim, weight_decay=0.001,
                    lr_scheduler_type="linear", seed=3407, report_to="none", dataset_num_proc=1, save_strategy="no",
                    bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported())
    try:
        trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=ds, args=cfg, callbacks=[CB()])
    except TypeError:
        trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds, args=cfg, callbacks=[CB()])
    torch.cuda.reset_peak_memory_stats(); PEAK["nvml"] = 0
    t = time.time()
    tr = trainer.train()
    RES["train_s"] = round(time.time() - t, 1)
    RES["losses"] = [round(h["loss"], 4) for h in trainer.state.log_history if "loss" in h]
    RES["grad_norms"] = [round(float(h["grad_norm"]), 4) for h in trainer.state.log_history if "grad_norm" in h]
    RES["step_s"] = STEP["t"]
    st = sorted(STEP["t"][5:]) or sorted(STEP["t"])
    RES["step_median_s"] = st[len(st) // 2] if st else None
    RES["step_p10_p90"] = [st[int(0.1 * (len(st) - 1))], st[int(0.9 * (len(st) - 1))]] if st else None
    RES["step0_s"] = STEP["t"][0] if STEP["t"] else None
    RES["table_per_step"] = STEP["tab"][-3:]
    RES["table_stats_total"] = dict(FROZEN_TABLE_STATS)
    log("TRAINED", RES["train_s"], "s; median step", RES["step_median_s"], "losses", RES["losses"])
    mem("train_peak")
    dump()

    # ------------------------------------------------------------------ gather micro-benchmark (after training: no effect on it)
    try:
        from unsloth_zoo.frozen_table_store import iter_frozen_table_modules, frozen_table_next_step
        cap = []
        hooks = [m.register_forward_pre_hook(lambda mod, a, k: cap.append((mod, tuple(x.detach().clone() if torch.is_tensor(x) else x for x in a), dict(k))) or None, with_kwargs=True)
                 for _, m in iter_frozen_table_modules(model)]
        model.eval()
        # An unseen row (training draws from the first rows): its first gather reads table rows the steps did not touch.
        ids = tok(texts[-1], return_tensors="pt", truncation=True, max_length=args.seq).input_ids.cuda()
        from unsloth_zoo.frozen_table_store import FROZEN_TABLE_STATS as _FTS
        s0 = dict(_FTS)
        with torch.no_grad():
            model(input_ids=ids)
        for h in hooks:
            h.remove()
        RES["gather_unseen_forward_stats"] = {k: _FTS.get(k, 0) - s0.get(k, 0) for k in _FTS}
        gb = []
        for mod, a, k in cap[:4]:
            times_cold, times_warm = [], []
            for i in range(6):
                frozen_table_next_step()  # drop the memo: a real gather each call
                torch.cuda.synchronize(); t = time.perf_counter()
                with torch.no_grad():
                    mod(*a, **k)
                torch.cuda.synchronize(); times_cold.append(time.perf_counter() - t)
            for i in range(6):
                torch.cuda.synchronize(); t = time.perf_counter()
                with torch.no_grad():
                    mod(*a, **k)
                torch.cuda.synchronize(); times_warm.append(time.perf_counter() - t)
            gb.append({"ids_shape": [list(x.shape) for x in a if torch.is_tensor(x)], "n_tokens": int(ids.numel()),
                       "gather_ms_nomemo": [round(1000 * x, 2) for x in times_cold], "gather_ms_memo": [round(1000 * x, 2) for x in times_warm]})
        RES["gather_bench"] = {"calls_per_forward": len(cap), "per_call": gb}
        log("GATHER", RES["gather_bench"])
    except Exception as e:
        RES["gather_bench_error"] = f"{type(e).__name__}: {e}"[:1500]
        traceback.print_exc()
    dump()

    # ------------------------------------------------------------------ perplexity (llama-perplexity's recipe), base vs LoRA
    if args.ppl_file:
        import math

        @torch.no_grad()
        def ppl(path, n=512):
            ids_ = tok(open(path).read(), add_special_tokens=False)["input_ids"]
            add_bos = bool(getattr(tok, "add_bos_token", False)) and tok.bos_token_id is not None
            n_chunk = min(args.ppl_chunks, len(ids_) // n)
            first, nll, cnt = n // 2, 0.0, 0
            for c in range(n_chunk):
                chunk = list(ids_[c * n:(c + 1) * n])
                if add_bos:
                    chunk[0] = tok.bos_token_id
                x = torch.tensor([chunk], device="cuda")
                lp = torch.log_softmax(model(input_ids=x).logits.float()[0][first:n - 1], -1)
                nll += float(-lp.gather(1, x[0, first + 1:n, None]).sum()); cnt += n - 1 - first
            return {"ppl": math.exp(nll / cnt), "chunks": n_chunk, "tokens": len(ids_), "add_bos": add_bos}
        model.eval()
        try:
            RES["ppl_lora"] = ppl(args.ppl_file)
            with model.disable_adapter():
                RES["ppl_base"] = ppl(args.ppl_file)
            log("PPL", RES["ppl_base"], RES["ppl_lora"])
        except Exception as e:
            RES["ppl_error"] = f"{type(e).__name__}: {e}"[:1500]
            traceback.print_exc()
        dump()

    # ------------------------------------------------------------------ reference logits + generate
    prompt = [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]
    pids = tok.apply_chat_template(prompt, add_generation_prompt=True, return_tensors="pt")
    if not torch.is_tensor(pids):
        pids = pids["input_ids"]
    pids = pids.cuda()
    model.eval()
    with torch.no_grad():
        lg = model(input_ids=pids).logits[0, -8:].float().cpu()
        lg2 = model(input_ids=pids).logits[0, -8:].float().cpu()
        with model.disable_adapter():
            lb = model(input_ids=pids).logits[0, -8:].float().cpu()
    # Same process, same input twice: the run-to-run noise floor of this forward.
    RES["ref_repeat_max_abs"] = float((lg - lg2).abs().max())
    RES["ref_adapter_effect_max_abs"] = float((lg - lb).abs().max())
    torch.save({"ids": pids.cpu(), "logits": lg, "base_logits": lb}, os.path.join(args.out, "ref_logits.pt"))
    if not args.no_gen:
        FastLanguageModel.for_inference(model)
        for rep in range(max(1, args.gen_repeat)):
            torch.cuda.synchronize(); t = time.time()
            with torch.no_grad():
                g = model.generate(input_ids=pids, max_new_tokens=64 if rep == 0 else 32, do_sample=False)
            torch.cuda.synchronize(); dt = time.time() - t
            new = g[0, pids.shape[1]:]
            rec = {"text": tok.decode(new, skip_special_tokens=True), "tokens": int(new.numel()), "s": round(dt, 2),
                   "tok_s": round(new.numel() / dt, 2)}
            if rep == 0:
                RES["gen"] = rec
            else:
                RES.setdefault("gen_repeats", []).append(rec)
            log("GEN", rep, rec)
        mem("after_gen")
    dump()

    # ------------------------------------------------------------------ save + GGUF LoRA export
    if not args.no_save:
        ad = os.path.join(args.out, "adapter")
        model.save_pretrained(ad); tok.save_pretrained(ad)
        RES["adapter_files"] = {f: os.path.getsize(os.path.join(ad, f)) for f in os.listdir(ad)}
        try:
            RES["adapter_config"] = {k: v for k, v in json.load(open(os.path.join(ad, "adapter_config.json"))).items()
                                     if k in ("base_model_name_or_path", "r", "lora_alpha", "target_modules", "target_parameters") or "gguf" in k or "unsloth" in k}
        except Exception as e:
            RES["adapter_config"] = repr(e)
        log("SAVED", RES["adapter_files"], RES["adapter_config"])
        dump()
    if not args.no_export:
        tee = Tee(sys.stdout)
        rec = {}
        t = time.time()
        try:
            with contextlib.redirect_stdout(tee):
                r = model.save_pretrained_gguf(os.path.join(args.out, "lora_gguf"), tok, save_method="lora")
            rec["ok"] = True; rec["ret"] = str(r)[:500]
        except Exception as e:
            rec["ok"] = False; rec["error"] = f"{type(e).__name__}: {e}"[:3000]
            traceback.print_exc()
        rec["s"] = round(time.time() - t, 1)
        rec["tail"] = tee.buf.getvalue()[-2000:]
        gd = os.path.join(args.out, "lora_gguf")
        rec["files"] = {f: os.path.getsize(os.path.join(gd, f)) for f in os.listdir(gd)} if os.path.isdir(gd) else {}
        RES["lora_gguf"] = rec
        log("EXPORT", rec["ok"], rec.get("error", "")[:500], rec["files"])
    RES["status"] = "OK"
except BaseException as e:
    RES["status"] = "FAIL"
    RES["error"] = f"{type(e).__name__}: {e}"[:4000]
    RES["traceback"] = traceback.format_exc()[-6000:]
    traceback.print_exc()
    try:
        mem("at_fail")
    except Exception:
        pass
RES["wall_s"] = round(time.time() - T0, 1)
dump()
log("DONE", RES["status"], RES.get("error", "")[:800])
