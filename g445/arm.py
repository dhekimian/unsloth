"""G445 one arm: LoRA (r16, attention + MLP + experts), unsloth GC, N steps on fixed wikitext ids.
Per step: time, loss, dynamo graph count. Census: every dynamo compile (code object, recompile reason, times)."""
import argparse, collections, json, os, time
ap = argparse.ArgumentParser()
ap.add_argument("--name", required = True); ap.add_argument("--path", required = True)
ap.add_argument("--gguf", default = ""); ap.add_argument("--text", required = True); ap.add_argument("--out", required = True)
ap.add_argument("--steps", type = int, default = 12); ap.add_argument("--bs", type = int, default = 1)
ap.add_argument("--ctx", type = int, default = 1024); ap.add_argument("--dtype", default = "bf16")
ap.add_argument("--targets", default = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,out_proj")
args = ap.parse_args()
if os.environ.get("G445_TARGETS"):
    args.targets = os.environ["G445_TARGETS"].replace(";", ",")
import torch
import torch._dynamo.utils as du
try:
    du.set_compilation_metrics_limit(100000)
except Exception as e:
    print("metrics limit", e)
import unsloth, unsloth_zoo
from unsloth import FastLanguageModel
rec = {"name": args.name, "unsloth_file": unsloth.__file__, "unsloth_version": unsloth.__version__,
       "zoo_file": unsloth_zoo.__file__, "zoo_version": unsloth_zoo.__version__, "torch": torch.__version__,
       "device": torch.cuda.get_device_name(), "args": vars(args)}
print("RECORD arm", json.dumps({k: rec[k] for k in ("name", "unsloth_file", "zoo_file", "zoo_version", "torch", "device")}), flush = True)
GB = 2**30
dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
t0 = time.time()
kw = dict(max_seq_length = args.ctx, dtype = dtype, load_in_4bit = False)
if args.gguf:
    kw.update(gguf_file = args.gguf, gguf_packed = True)
model, tok = FastLanguageModel.from_pretrained(args.path, **kw)
rec["load_s"] = time.time() - t0
rec["census_load"] = getattr(model, "_unsloth_gguf_packed_census", None)
model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none", random_state = 0,
                                         target_modules = args.targets.split(","), use_gradient_checkpointing = "unsloth")
rec["shared_modules"] = sum(1 for m in model.modules() if m.__dict__.get("_unsloth_gguf_shared", False))
rec["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
t = getattr(tok, "tokenizer", tok)
ids = t(open(args.text).read(), add_special_tokens = False)["input_ids"][: args.steps * args.bs * args.ctx]
ids = torch.tensor(ids).view(args.steps, args.bs, args.ctx)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr = 2e-4)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 5))
torch.cuda.reset_peak_memory_stats()
model.train()
du.counters.clear()
losses, secs, graphs = [], [], []
for i in range(args.steps):
    x = ids[i].cuda()
    torch.cuda.synchronize(); ts = time.time()
    loss = model(input_ids = x, labels = x).loss
    loss.backward(); opt.step(); sched.step(); opt.zero_grad(set_to_none = True)
    torch.cuda.synchronize()
    losses.append(float(loss)); secs.append(time.time() - ts)
    graphs.append(du.counters["stats"]["unique_graphs"])
    print(f"RECORD step {i} loss {losses[-1]:.5f} {secs[-1]:.2f}s graphs {graphs[-1]}", flush = True)
rec.update(losses = losses, step_s = secs, graphs = graphs, peak_alloc_gb = torch.cuda.max_memory_allocated() / GB,
           peak_reserved_gb = torch.cuda.max_memory_reserved() / GB)
steady = sorted(secs[4:])
rec["steady_median"] = steady[len(steady) // 2] if steady else None
rec["steady_p10_p90"] = (steady[len(steady) // 10], steady[(len(steady) * 9) // 10]) if steady else None
rec["graph_breaks"] = {str(k): v for k, v in du.counters["graph_break"].items()}
rec["recompile_counters"] = dict(du.counters["recompiles"]) if "recompiles" in du.counters else None
try:
    from unsloth.models import _block_compile as bc
    rec["block_stats"] = json.loads(json.dumps(bc.get_block_compile_stats(), default = str))
except Exception as e:
    rec["block_stats"] = repr(e)
census = []
try:
    for m in du.get_compilation_metrics():
        g = lambda k: getattr(m, k, None)
        census.append({k: g(k) for k in ("compile_id", "co_name", "co_filename", "co_firstlineno", "recompile_reason",
                                          "entire_frame_compile_time_s", "backend_compile_time_s",
                                          "inductor_compile_time_s", "aot_autograd_cumulative_compile_time_us",
                                          "inductor_cumulative_compile_time_us", "dynamo_cumulative_compile_time_us",
                                          "graph_op_count", "graph_node_count", "guard_count", "fail_type", "fail_reason",
                                          "num_triton_bundles", "is_forward")})
except Exception as e:
    census = repr(e)
rec["census"] = census
if isinstance(census, list):
    agg = collections.OrderedDict()
    for c in census:
        key = f"{c['co_name']} {os.path.basename(str(c['co_filename']))}:{c['co_firstlineno']}"
        a = agg.setdefault(key, {"frames": 0, "graphs": 0, "frame_s": 0.0, "reasons": collections.Counter()})
        a["frames"] += 1
        a["graphs"] += 1 if (c.get("graph_op_count") or 0) > 0 else 0
        a["frame_s"] += c.get("entire_frame_compile_time_s") or 0.0
        r = (c.get("recompile_reason") or "").split("\n")[0][:200]
        if r:
            a["reasons"][r] += 1
    rec["census_by_code"] = {k: {**v, "reasons": v["reasons"].most_common(8)} for k, v in agg.items()}
    for k, v in sorted(agg.items(), key = lambda kv: -kv[1]["frame_s"])[:25]:
        print(f"RECORD census {v['frames']:4d} frames {v['graphs']:4d} graphs {v['frame_s']:8.1f}s  {k}  {v['reasons'].most_common(3)}", flush = True)
try:
    ct = du.compile_times(repr = "csv", aggregate = True)
    rec["compile_times"] = dict(zip(ct[0], ct[1]))
except Exception as e:
    rec["compile_times"] = repr(e)
json.dump(rec, open(args.out, "w"), indent = 1, default = str)
keys = ("name", "shared_modules", "trainable", "load_s", "steady_median", "steady_p10_p90", "peak_alloc_gb", "peak_reserved_gb", "unsloth_file", "zoo_file")
print("RECORD summary", json.dumps({**{k: rec.get(k) for k in keys}, "step0": secs[0], "first4": sum(secs[:4]), "graphs_final": graphs[-1]}, default = str), flush = True)
print("RECORD losses", json.dumps([round(v, 5) for v in losses]), flush = True)
print("RECORD step_s", json.dumps([round(v, 2) for v in secs]), "graphs", graphs, flush = True)
