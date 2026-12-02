"""G387: one LoRA arm (GGUF packed / bf16 / NF4) on pre-tokenized data: load, eval before, N steps, eval after,
peak GPU + host memory, adapter save + reload check. Writes one JSON.

usage: arm.py --name N --mode gguf|bf16|nf4 --path DIR [--gguf FILE] --ids ids.pt --out J --adapter-dir D
"""

import argparse
import json
import os
import threading
import time
import traceback

os.environ.setdefault("UNSLOTH_DISABLE_AUTO_UPDATES", "1")
ap = argparse.ArgumentParser()
ap.add_argument("--name", required = True)
ap.add_argument("--mode", required = True, choices = ["gguf", "bf16", "nf4"])
ap.add_argument("--path", required = True)
ap.add_argument("--gguf", default = None)
ap.add_argument("--ids", required = True)
ap.add_argument("--out", required = True)
ap.add_argument("--adapter-dir", required = True)
ap.add_argument("--r", type = int, default = 16)
ap.add_argument("--lr", type = float, default = 2e-4)
ap.add_argument("--warmup", type = int, default = 5)
ap.add_argument("--dtype", default = "bf16", choices = ["bf16", "fp16"])
ap.add_argument("--targets", default = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,out_proj")
args = ap.parse_args()

import torch  # noqa: E402

GB = 2**30


def _nvml_proc_used():
    import ctypes
    try:
        nv = ctypes.CDLL("libnvidia-ml.so.1")
        nv.nvmlInit_v2()
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        h = ctypes.c_void_p()
        if nv.nvmlDeviceGetHandleByUUID(("GPU-" + uuid).encode(), ctypes.byref(h)) != 0:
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


torch.cuda.init()
_ctx = torch.zeros(1, device = "cuda")
torch.cuda.synchronize()
NV0 = _nvml_proc_used()
PEAK = {"nvml": NV0, "rss": _rss()}


def _sampler():
    while True:
        PEAK["nvml"] = max(PEAK["nvml"], _nvml_proc_used())
        PEAK["rss"] = max(PEAK["rss"], _rss())
        time.sleep(0.05)


threading.Thread(target = _sampler, daemon = True).start()

import unsloth  # noqa: F401,E402
from unsloth import FastLanguageModel  # noqa: E402

rec = {"name": args.name, "mode": args.mode, "gguf": args.gguf, "path": args.path, "device": torch.cuda.get_device_name(),
       "total_gb": torch.cuda.get_device_properties(0).total_memory / GB, "unsloth_file": unsloth.__file__}


def phase(tag):
    torch.cuda.synchronize()
    rec[f"{tag}_alloc_gb"] = torch.cuda.memory_allocated() / GB
    rec[f"{tag}_peak_alloc_gb"] = torch.cuda.max_memory_allocated() / GB
    rec[f"{tag}_peak_reserved_gb"] = torch.cuda.max_memory_reserved() / GB
    rec[f"{tag}_nvml_peak_gb"] = (PEAK["nvml"] - NV0) / GB
    rec[f"{tag}_rss_peak_gb"] = PEAK["rss"] / GB
    rec[f"{tag}_rss_now_gb"] = _rss() / GB


def reset_peaks():
    torch.cuda.reset_peak_memory_stats()
    PEAK["nvml"] = _nvml_proc_used()
    PEAK["rss"] = _rss()


def save():
    json.dump(rec, open(args.out, "w"), indent = 1, default = str)


def eval_loss(m, ids):
    m.eval()
    out = []
    with torch.no_grad():
        for x in ids:
            x = x[None].cuda()
            out.append(float(m(input_ids = x, labels = x).loss))
    return out


try:
    ids = torch.load(args.ids)
    ev, tr = ids["eval"], ids["train"]
    rec["ctx"], rec["steps"], rec["eval_chunks"] = tr.shape[1], tr.shape[0], ev.shape[0]
    t0 = time.time()
    kw = dict(max_seq_length = tr.shape[1], dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16)
    rec["dtype"] = args.dtype
    if args.mode == "gguf":
        model, tok = FastLanguageModel.from_pretrained(args.path, gguf_file = args.gguf, gguf_packed = True, load_in_4bit = False, **kw)
    else:
        model, tok = FastLanguageModel.from_pretrained(args.path, load_in_4bit = args.mode == "nf4", load_in_16bit = args.mode == "bf16", **kw)
    rec["load_s"] = time.time() - t0
    rec["model_class"] = type(model).__name__
    census = getattr(model, "_unsloth_gguf_packed_census", None) or getattr(getattr(model, "model", None), "_unsloth_gguf_packed_census", None)
    if census:
        rec["census"] = {k: v for k, v in census.items() if k != "dequantized"}
    rec["embed_device"] = str(model.get_input_embeddings().weight.device)
    phase("load")
    print("RECORD loaded", {k: v for k, v in rec.items() if k.startswith("load")}, flush = True)
    save()

    reset_peaks()
    rec["eval_base_chunks"] = eval_loss(model, ev)
    rec["eval_base"] = sum(rec["eval_base_chunks"]) / len(ev)
    phase("eval")
    print("RECORD eval_base", rec["eval_base"], flush = True)
    save()

    names = [n for n, _ in model.named_modules()]
    has_vision = any(("visual" in n or "vision" in n) for n in names)
    rec["has_vision_modules"] = has_vision
    tl = args.targets.split(",")
    targets = (r"^(?!.*(visual|vision|mtp)).*\.(" + "|".join(tl) + r")$") if has_vision else tl
    model = FastLanguageModel.get_peft_model(
        model, r = args.r, lora_alpha = args.r, lora_dropout = 0, bias = "none", random_state = 0,
        target_modules = targets, use_gradient_checkpointing = "unsloth",
    )
    params = [p for p in model.parameters() if p.requires_grad]
    rec["trainable"] = sum(p.numel() for p in params)
    rec["lora_modules"] = sum(1 for n, _ in model.named_modules() if n.endswith("lora_A"))
    opt = torch.optim.AdamW(params, lr = args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup)))
    reset_peaks()
    model.train()
    losses, secs = [], []
    for i, x in enumerate(tr):
        x = x[None].cuda()
        torch.cuda.synchronize()
        t = time.time()
        loss = model(input_ids = x, labels = x).loss
        loss.backward()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none = True)
        torch.cuda.synchronize()
        losses.append(float(loss))
        secs.append(time.time() - t)
        print(f"RECORD step {i} loss {losses[-1]:.4f} {secs[-1]:.2f}s", flush = True)
        if i in (0, 4):
            rec[f"train_peak_alloc_gb_after_step{i}"] = torch.cuda.max_memory_allocated() / GB
    phase("train")
    rec["losses"], rec["step_s"] = losses, secs
    steady = sorted(secs[5:])
    if steady:
        rec["step_s_median"] = steady[len(steady) // 2]
        rec["step_s_p10"] = steady[len(steady) // 10]
        rec["step_s_p90"] = steady[(len(steady) * 9) // 10]
        rec["tok_per_s"] = tr.shape[1] / rec["step_s_median"]
    rec["loss_first"] = losses[0]
    rec["loss_last10"] = sum(losses[-10:]) / len(losses[-10:])
    save()

    rec["eval_after_chunks"] = eval_loss(model, ev)
    rec["eval_after"] = sum(rec["eval_after_chunks"]) / len(ev)
    print("RECORD eval_after", rec["eval_after"], flush = True)
    save()

    # adapter save + reload into the live model (zero, load, compare bitwise, recheck one eval chunk)
    t = time.time()
    model.save_pretrained(args.adapter_dir)
    rec["adapter_save_s"] = time.time() - t
    rec["adapter_files"] = {f: os.path.getsize(os.path.join(args.adapter_dir, f)) for f in os.listdir(args.adapter_dir)}
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    live = {k: v.detach().float().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.zero_()
    saved = load_file(os.path.join(args.adapter_dir, "adapter_model.safetensors"))
    res = set_peft_model_state_dict(model, saved)
    rec["reload_unexpected"] = len(getattr(res, "unexpected_keys", []) or [])
    back = {k: v.detach().float().cpu() for k, v in get_peft_model_state_dict(model).items()}
    rec["reload_tensors"] = len(back)
    rec["reload_bitwise"] = all(torch.equal(live[k], back[k]) for k in live) and len(live) == len(back)
    rec["reload_eval_chunk0"] = eval_loss(model, ev[:1])[0]
    rec["reload_eval_chunk0_diff"] = rec["reload_eval_chunk0"] - rec["eval_after_chunks"][0]
    rec["status"] = "OK"
except torch.OutOfMemoryError as e:
    rec["status"] = "OOM_AT_LOAD" if "load_s" not in rec else "OOM"
    rec["error"] = str(e)[:600]
    try:
        phase("oom")
    except Exception:
        pass
except Exception:  # noqa: BLE001
    rec["status"] = "ERROR"
    rec["error"] = traceback.format_exc()[-3000:]
print("RECORD summary", json.dumps({k: v for k, v in rec.items() if not isinstance(v, (list, dict))}, default = str), flush = True)
if rec.get("error"):
    print(rec["error"], flush = True)
save()
