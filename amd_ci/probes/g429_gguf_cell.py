#!/usr/bin/env python3
"""Cell for the G429 GGUF probe (unsloth #20836 merged, from G400): one packed GGUF LoRA run in a fresh process (custom loop, as G387's
arm), counting per step the saved-for-backward tensors whose (shape, dtype) is a GGUF Linear's dense weight, and the
step's allocator peak above its start. JSON to --out."""
import argparse, collections, json, os, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required = True)
ap.add_argument("--gguf", required = True)
ap.add_argument("--out", required = True)
ap.add_argument("--steps", type = int, default = 6)
ap.add_argument("--seq", type = int, default = 1024)
a = ap.parse_args()
rec = {"stage": "start"}


def save():
    with open(a.out, "w", encoding = "utf-8") as f:
        json.dump(rec, f, indent = 1, default = str)


try:
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import torch
    import transformers
    rec["unsloth_file"] = unsloth.__file__
    rec["torch"] = torch.__version__
    rec["hip"] = getattr(torch.version, "hip", None)
    rec["transformers"] = transformers.__version__
    try:
        import unsloth_zoo
        rec["zoo"] = getattr(unsloth_zoo, "__version__", None)
    except Exception:
        pass
    rec["device"] = torch.cuda.get_device_name()
    rec["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
    rec["stage"] = "load"
    save()
    t0 = time.time()
    model, tok = FastLanguageModel.from_pretrained(a.repo, gguf_file = a.gguf, gguf_packed = True, max_seq_length = a.seq,
                                                   dtype = torch.bfloat16, load_in_4bit = False)
    rec["load_s"] = time.time() - t0
    rec["load_alloc_gb"] = torch.cuda.memory_allocated() / 2**30
    from unsloth.models import gguf_packed as gp
    rec["gguf_ops"] = gp.gguf_ops().name
    # Engagement: count calls into the opaque ops' implementations. _gguf_cacheable is looked up through the
    # module globals by both _gguf_mm_impl and _gguf_dense_impl (eager and torch.ops dispatch alike), and runs
    # outside any traced graph, so wrapping it never changes what dynamo compiles. Absent on the base.
    ENG = collections.Counter()
    try:
        from unsloth.kernels import dequant_cache as dc
        rec["has_gguf_ops"] = bool(getattr(dc, "_HAS_GGUF_OPS", False))
        rec["dq_mode"] = str(getattr(dc, "_MODE", None))
        if hasattr(dc, "_gguf_cacheable"):
            _orig = dc._gguf_cacheable

            def _counted(packed, dtype, _o = _orig):
                ENG["impl_calls"] += 1
                return _o(packed, dtype)

            dc._gguf_cacheable = _counted
        else:
            rec["engagement_hook"] = "absent (no _gguf_cacheable in this state)"
        lin = next(m for m in model.modules() if isinstance(m, gp.UnslothGGUFLinear))
        pk = next((t for n, t in list(lin.named_buffers()) + list(lin.named_parameters()) if t.dtype == torch.uint8), None)
        if hasattr(dc, "gguf_route") and pk is not None:
            rec["gguf_route_sample"] = bool(dc.gguf_route(pk, gp.gguf_ops().name == "reference"))
    except Exception as e:
        rec["engagement_error"] = repr(e)
    rec["engagement"] = ENG
    shapes = collections.Counter(tuple(m.shape) for m in model.modules() if isinstance(m, gp.UnslothGGUFLinear))
    rec["gguf_linears"] = sum(shapes.values())
    rec["dense_weight_gb"] = sum(x * y * 2 * n for (x, y), n in shapes.items()) / 2**30
    model = FastLanguageModel.get_peft_model(
        model, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none", use_gradient_checkpointing = "unsloth",
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        random_state = 3407,
    )
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-4)
    torch.manual_seed(0)
    x = torch.randint(100, 20000, (1, a.seq), device = "cuda")
    keys = {(s, torch.bfloat16) for s in shapes} | {((s[1], s[0]), torch.bfloat16) for s in shapes}
    rec["steps"] = []
    rec["stage"] = "train"
    save()
    for i in range(a.steps):
        saved = collections.Counter()

        def pack(t):
            if isinstance(t, torch.Tensor) and (tuple(t.shape), t.dtype) in keys:
                saved[tuple(t.shape)] += 1
            return t

        torch.cuda.synchronize()
        start = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            loss = model(input_ids = x, labels = x).loss
            loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        torch.cuda.synchronize()
        rec["engagement"] = dict(ENG)
        rec["steps"].append({"impl_calls_cum": ENG["impl_calls"], "loss": float(loss), "saved_dense": sum(saved.values()),
                             "saved_dense_gb": sum(p * q * 2 * n for (p, q), n in saved.items()) / 2**30,
                             "peak_above_start_gb": (torch.cuda.max_memory_allocated() - start) / 2**30,
                             "s": time.time() - t})
        save()
    try:
        from unsloth.kernels import dequant_cache as dc
        rec["dq_stats"] = dict(dc.STATS)
        rec["gguf_route"] = bool(getattr(dc, "gguf_route", None))
        rec["engagement"] = dict(ENG)
    except Exception as e:
        rec["dq_stats"] = repr(e)
    rec["stage"] = "done"
except Exception:
    rec["error"] = traceback.format_exc()[-4000:]
save()
