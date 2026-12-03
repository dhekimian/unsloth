#!/usr/bin/env python3
"""One cell of the unsloth #21044 check. Observes only; JSON to --out (never stdout), rewritten after every step.

--leg schemes: per QAT scheme (int4, int8-int4, fp8-int4, fp8-fp8), a tiny PEFT block prepared with
  _prepare_model_for_qat(model, scheme, lora_mode="merged"), forward + backward with UNSLOTH_QAT_LORA_FUSED=1 and =0.
  Records fused_stats() call / fallback deltas, on vs off bitwise equality, finiteness, and sha256 of the output and
  every gradient (so base and head can be compared bitwise). A failure while building the model is recorded with
  stage "build" (the scheme cannot be built on this host); one in forward / backward with stage "run".
--leg compile: int8-int4, UNSLOTH_QAT_LORA_FUSED=1, torch.compile(fullgraph=True) vs eager: graph breaks, fused calls,
  output bitwise vs eager, max abs grad difference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--leg", choices = ("schemes", "compile"), required = True)
ap.add_argument("--out", required = True, type = Path)
a = ap.parse_args()
res: dict = {"leg": a.leg, "stage": "start"}


def dump():
    a.out.write_text(json.dumps(res, indent = 1, default = str), encoding = "utf-8")


def sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().view(-1).view(__import__("torch").uint8).numpy().tobytes()).hexdigest()[:16]


dump()
try:
    import torch
    import transformers
    import peft
    import unsloth  # noqa: F401
    import unsloth_zoo
    from unsloth.models import _qat_lora_merged as qlm
    from unsloth.models._utils import _prepare_model_for_qat
    import torchao
    try:
        import triton
        tv = triton.__version__
    except Exception as e:  # noqa: BLE001
        tv = f"absent: {e!r}"[:200]
    cc = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
    res["versions"] = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None), "triton": tv,
                       "torchao": torchao.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
                       "unsloth_zoo": getattr(unsloth_zoo, "__version__", None),
                       "device": torch.cuda.get_device_name() if cc else "cpu", "cc": cc}
    res["unsloth_file"] = unsloth.__file__
    try:
        from unsloth.kernels import qat_int4
        res["qat_int4_symmetric_kernel_present"] = hasattr(qat_int4, "_int4_symmetric_kernel")
        res["qat_int4_supported_probe"] = bool(qat_int4.supported(
            torch.zeros(256, 256, device = "cuda", dtype = torch.float32),
            torch.zeros(256, 256, device = "cuda", dtype = torch.bfloat16), 32))
    except Exception as e:  # noqa: BLE001
        res["qat_int4_error"] = repr(e)[:300]
    res["stage"] = "imported"
    dump()
except Exception:
    res["stage"] = "import_failed"
    res["error"] = traceback.format_exc()[-3000:]
    dump()
    raise SystemExit(0)

DIM = 256
dtype = torch.bfloat16


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = transformers.PretrainedConfig(tie_word_embeddings = False)
        self.embed_tokens = torch.nn.Embedding(64, DIM)
        self.up_proj = torch.nn.Linear(DIM, 3 * DIM, bias = False)
        self.down_proj = torch.nn.Linear(3 * DIM, DIM, bias = False)
        self.lm_head = torch.nn.Linear(DIM, 64, bias = False)

    def get_input_embeddings(self): return self.embed_tokens
    def get_output_embeddings(self): return self.lm_head
    def forward(self, x): return self.down_proj(torch.relu(self.up_proj(x)))


def build(scheme):
    os.environ["UNSLOTH_QAT_WEIGHT_MEMO"] = "0"
    torch.manual_seed(0)
    m = peft.get_peft_model(Block().to("cuda", dtype), peft.LoraConfig(r = 16, lora_alpha = 32,
                            target_modules = ["up_proj", "down_proj"], lora_dropout = 0.0))
    for n, p in m.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std = 0.02)
    return _prepare_model_for_qat(m, scheme, lora_mode = "merged")


def run(model, compile_ = False):
    torch.manual_seed(1)
    x = torch.randn(4, 9, DIM, device = "cuda", dtype = dtype, requires_grad = True)
    f = torch.compile(model, fullgraph = True) if compile_ else model
    out = f(x)
    params = [p for n, p in model.named_parameters() if "lora_" in n]
    grads = torch.autograd.grad(out.float().square().sum(), [x, *params])
    torch.cuda.synchronize()
    return out.detach(), [g.detach() for g in grads]


if a.leg == "schemes":
    res["schemes"] = {}
    for scheme in ["int4", "int8-int4", "fp8-int4", "fp8-fp8"]:
        r = {"stage": "build"}
        res["schemes"][scheme] = r
        try:
            got = {}
            for flag in ("1", "0"):
                os.environ["UNSLOTH_QAT_LORA_FUSED"] = flag
                r["stage"] = "build"
                model = build(scheme)
                r["stage"] = "run"
                s0 = dict(qlm.fused_stats())
                out, grads = run(model)
                s1 = dict(qlm.fused_stats())
                got[flag] = (out, grads, s1.get("calls", 0) - s0.get("calls", 0), s1.get("fallbacks", 0) - s0.get("fallbacks", 0))
                del model
            o1, g1, c1, f1 = got["1"]
            o0, g0, c0, f0 = got["0"]
            r.update({"stage": "done", "fused_calls_on": c1, "fused_calls_off": c0, "fallbacks_on": f1, "fallbacks_off": f0,
                      "bitwise_on_vs_off": bool(torch.equal(o1, o0) and all(torch.equal(x, y) for x, y in zip(g1, g0))),
                      "finite": bool(torch.isfinite(o1).all() and all(torch.isfinite(g.float()).all() for g in g1)
                                     and torch.isfinite(o0).all() and all(torch.isfinite(g.float()).all() for g in g0)),
                      "out_sha_on": sha(o1), "grad_sha_on": [sha(g) for g in g1],
                      "out_sha_off": sha(o0), "grad_sha_off": [sha(g) for g in g0],
                      "out_absmax": float(o1.float().abs().max())})
        except Exception as e:  # noqa: BLE001
            r["error"] = repr(e)[:400]
            r["traceback"] = traceback.format_exc()[-2000:]
        dump()
    res["fused_stats_end"] = dict(qlm.fused_stats())
    res["stage"] = "done"
    dump()
else:
    import torch._dynamo
    from torch._dynamo.utils import counters
    os.environ["UNSLOTH_QAT_LORA_FUSED"] = "1"
    torch._dynamo.reset()
    counters.clear()
    c = {"stage": "build"}
    res["compile"] = c
    try:
        model = build("int8-int4")
        c["stage"] = "compile_run"
        b = qlm.fused_stats()["calls"]
        out_c, grads_c = run(model, compile_ = True)
        c["fused_calls"] = qlm.fused_stats()["calls"] - b
        c["graph_breaks"] = sum(counters["graph_break"].values())
        c["unique_graphs"] = counters["stats"]["unique_graphs"]
        c["stage"] = "eager_run"
        model2 = build("int8-int4")
        out_e, grads_e = run(model2)
        c["out_bitwise_vs_eager"] = bool(torch.equal(out_c, out_e))
        c["grad_maxabs_vs_eager"] = max(float((x.float() - y.float()).abs().max()) for x, y in zip(grads_c, grads_e))
        c["finite"] = bool(torch.isfinite(out_c).all() and all(torch.isfinite(g.float()).all() for g in grads_c))
        c["out_sha"] = sha(out_c)
        c["stage"] = "done"
    except Exception as e:  # noqa: BLE001
        c["error"] = repr(e)[:800]
        c["traceback"] = traceback.format_exc()[-2500:]
    res["stage"] = "done"
    dump()
