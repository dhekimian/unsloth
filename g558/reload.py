"""G558: reload a saved Flash-Next GGUF LoRA the way a user does (from_pretrained(adapter dir)) and compare logits
with the trained model's reference logits. usage: reload.py --adapter D --ref ref_logits.pt --out reload.json"""
import argparse, contextlib, io, json, os, sys, time, traceback

os.environ.setdefault("UNSLOTH_DISABLE_AUTO_UPDATES", "1")
ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--gguf-file", default="", help="reload with gguf_file = this, gguf_packed = True (the hint's call)")
args = ap.parse_args()
R = {"adapter": args.adapter}
T0 = time.time()
try:
    import unsloth
    from unsloth import FastLanguageModel
    import torch
    R["unsloth_file"] = unsloth.__file__
    buf = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, s):
            sys.__stdout__.write(s); buf.write(s); return len(s)

    t = time.time()
    with contextlib.redirect_stdout(Tee()):
        kw = dict(gguf_file=args.gguf_file, gguf_packed=True) if args.gguf_file else {}
        R["call_kwargs"] = kw
        model, tok = FastLanguageModel.from_pretrained(args.adapter, max_seq_length=2048, **kw)
    R["load_s"] = round(time.time() - t, 1)
    R["load_notes"] = [l for l in buf.getvalue().splitlines() if ("16bit" in l or "16-bit" in l or "gguf" in l.lower())][:20]
    R["is_peft"] = hasattr(model, "peft_config")
    ref = torch.load(args.ref)
    model.eval()
    with torch.no_grad():
        lg = model(input_ids=ref["ids"].cuda()).logits[0, -8:].float().cpu()
    R["max_abs_diff"] = float((lg - ref["logits"]).abs().max())
    R["ref_absmax"] = float(ref["logits"].abs().max())
    R["argmax_equal"] = bool((lg.argmax(-1) == ref["logits"].argmax(-1)).all())
    with model.disable_adapter() if hasattr(model, "disable_adapter") else contextlib.nullcontext():
        with torch.no_grad():
            lb = model(input_ids=ref["ids"].cuda()).logits[0, -8:].float().cpu()
    R["adapter_effect_max_abs"] = float((lb - ref["logits"]).abs().max())
    if "base_logits" in ref:
        # Base forward across processes: the cross-process noise floor the LoRA difference compares against.
        R["base_max_abs_diff"] = float((lb - ref["base_logits"]).abs().max())
    R["status"] = "OK"
except BaseException as e:
    R["status"] = "FAIL"
    R["error"] = f"{type(e).__name__}: {e}"[:3000]
    R["traceback"] = traceback.format_exc()[-5000:]
    traceback.print_exc()
R["wall_s"] = round(time.time() - T0, 1)
json.dump(R, open(args.out, "w"), indent=1, default=str)
print("RELOAD", json.dumps({k: v for k, v in R.items() if k != "traceback"}, default=str)[:3000], flush=True)
