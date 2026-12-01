#!/usr/bin/env python3
"""Probe: the checkout's diffusion LoRA addmm epilogue on the real GPU.

Observes only. Per state: a synthetic stack check (routing, error vs fp32 and vs PEFT) and a FLUX.2 klein 4B render
with synthetic rank-32 adapters on 100 attention linears (none / 1 / 2 adapters, float / pinned 0-d tensor scales),
each config also rendered with the kill switch (PEFT's own forward) as that state's reference.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

MODEL = "unsloth/FLUX.2-klein-4B"
ENV = "UNSLOTH_DIFFUSION_LORA_ADDMM"


def load_module(checkout: Path, subdir: str):
    path = checkout / subdir / "core" / "inference" / "diffusion_lora_addmm.py"
    spec = importlib.util.spec_from_file_location("lora_addmm_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, str(path)


def stack_check(torch, la, dev, dt):
    from peft import LoraConfig, inject_adapter_in_model

    rows = []
    x = torch.randn(4096, 3072, device = dev, dtype = dt)
    for k in (1, 2, 3):
        for pinned in (False, True):
            torch.manual_seed(0)
            m = torch.nn.Sequential(torch.nn.Linear(3072, 3072)).to(dev, dt)
            names = [f"a{i}" for i in range(k)]
            for i, n in enumerate(names):
                m = inject_adapter_in_model(
                    LoraConfig(r = 32, lora_alpha = 32 + 8 * i, target_modules = ["0"]), m, adapter_name = n
                )
                torch.nn.init.normal_(m[0].lora_B[n].weight, std = 0.02)
            m[0].set_adapter(names)
            m = m.eval().requires_grad_(False)
            if pinned:
                m[0].scaling = {a: torch.tensor(float(v), device = dev) for a, v in m[0].scaling.items()}
            with torch.no_grad():
                ref = x.float() @ m[0].base_layer.weight.float().t() + m[0].base_layer.bias.float()
                for a in names:
                    ref += (x.float() @ m[0].lora_A[a].weight.float().t()) @ m[0].lora_B[a].weight.float().t() * float(
                        m[0].scaling[a]
                    )
                la.CALLS[:] = [0, 0]
                out = m(x)
                calls = list(la.CALLS)
                os.environ[ENV] = "0"
                peft = m(x)
                os.environ.pop(ENV)
            err = lambda y: float((y.float() - ref).norm() / ref.norm())  # noqa: E731
            rows.append(
                {
                    "k": k,
                    "pinned": pinned,
                    "calls": calls,
                    "err": err(out),
                    "peft_err": err(peft),
                    "finite": bool(torch.isfinite(out).all()),
                }
            )
    return rows


def render_check(torch, la, dev, dt, size, steps, repeats, model):
    import numpy as np
    from diffusers import DiffusionPipeline
    from peft import LoraConfig, inject_adapter_in_model

    t0 = time.perf_counter()
    pipe = DiffusionPipeline.from_pretrained(model, torch_dtype = dt).to(dev)
    res = {"pipeline": type(pipe).__name__, "load_s": round(time.perf_counter() - t0, 1)}
    tr = pipe.transformer
    targets = [n for n, mod in tr.named_modules() if isinstance(mod, torch.nn.Linear) and ".attn." in n][:100]
    res["lora_layers"] = len(targets)
    for i, name in enumerate(("a", "b")):
        torch.manual_seed(100 + i)
        tr = inject_adapter_in_model(
            LoraConfig(r = 32, lora_alpha = 32, target_modules = targets), tr, adapter_name = name
        )
        for n, mod in tr.named_modules():
            if hasattr(mod, "lora_B") and name in mod.lora_B:
                torch.nn.init.normal_(mod.lora_B[name].weight, std = 1e-3)
                mod.lora_A[name].to(dev, dt)
                mod.lora_B[name].to(dev, dt)
    tr.requires_grad_(False)
    lora = [mod for mod in tr.modules() if hasattr(mod, "lora_B") and hasattr(mod, "scaling")]
    floats = [dict(mod.scaling) for mod in lora]

    def configure(adapters, pinned):
        for mod, base in zip(lora, floats):
            mod.set_adapter(list(adapters) or ["a"])
            mod.enable_adapters(bool(adapters))
            mod.scaling = {
                a: (torch.tensor(float(v), dtype = torch.float32, device = dev) if pinned else float(v))
                for a, v in base.items()
            }
        # set_adapter / disable_adapters re-enable grads on adapter weights
        tr.requires_grad_(False)

    kwargs = dict(prompt = "a red fox sitting in a snowy forest, photograph", height = size, width = size,
                  num_inference_steps = steps)
    layers = getattr(pipe.text_encoder.config, "num_hidden_layers", 99)
    if layers < 27:  # tiny test pipes
        kwargs["text_encoder_out_layers"] = (1,)

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def render():
        g = torch.Generator(device = "cpu").manual_seed(1234)
        sync()
        t = time.perf_counter()
        with torch.no_grad():
            img = pipe(**kwargs, generator = g).images[0]
        sync()
        return np.asarray(img.convert("RGB")).astype(np.float64), time.perf_counter() - t

    def psnr(a, b):
        mse = float(((a - b) ** 2).mean())
        return 99.0 if mse == 0 else round(10 * np.log10(255.0 ** 2 / mse), 2)

    captured = {}

    def grab(_mod, args, kwargs):
        if "in" not in captured:
            clone = lambda v: v.detach().clone() if isinstance(v, torch.Tensor) else v  # noqa: E731
            captured["in"] = ([clone(a) for a in args], {k: clone(v) for k, v in kwargs.items()})

    def denoise():
        args, kw = captured["in"]
        with torch.no_grad():
            out = tr(*args, **kw)
        out = out[0] if isinstance(out, (tuple, list)) else getattr(out, "sample", out)
        return out.float()

    def rel(a, b):
        return float((a - b).norm() / b.norm())

    configure((), False)
    handle = tr.register_forward_pre_hook(grab, with_kwargs = True)
    render()  # warm-up, captures the first denoiser call's inputs
    handle.remove()
    render()
    images, configs = {}, {}
    for cfg, adapters, pinned in (
        ("none", (), False),
        ("k1_float", ("a",), False),
        ("k1_pinned", ("a",), True),
        ("k2_float", ("a", "b"), False),
        ("k2_pinned", ("a", "b"), True),
    ):
        configure(adapters, pinned)
        row, den = {}, {}
        for arm in ("peft", "epilogue") if adapters else ("epilogue",):
            if arm == "peft":
                os.environ[ENV] = "0"
            la.CALLS[:] = [0, 0]
            den[arm] = denoise()
            den[arm + "_again"] = denoise()
            times, imgs = [], []
            for _ in range(repeats):
                img, t = render()
                times.append(round(t, 3))
                imgs.append(img)
            row[arm] = {
                "calls": list(la.CALLS),
                "s": times,
                "finite": bool(np.isfinite(imgs[-1]).all()) and bool(torch.isfinite(den[arm]).all()),
                "psnr_aa": psnr(imgs[0], imgs[-1]),
                "den_aa": rel(den[arm + "_again"], den[arm]),
            }
            images[(cfg, arm)] = imgs[-1]
            os.environ.pop(ENV, None)
        if adapters:
            row["psnr_epilogue_vs_peft"] = psnr(images[(cfg, "epilogue")], images[(cfg, "peft")])
            row["psnr_vs_no_lora"] = psnr(images[(cfg, "epilogue")], images[("none", "epilogue")])
            row["den_epilogue_vs_peft"] = rel(den["epilogue"], den["peft"])
            row["den_vs_no_lora"] = rel(den["epilogue"], configs_den_none)
        else:
            configs_den_none = den["epilogue"]
        configs[cfg] = row
    res["configs"] = configs
    res["model"], res["size"], res["steps"], res["repeats"] = model, size, steps, repeats
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--subdir", default = "studio/backend")
    ap.add_argument("--size", type = int, default = 768)
    ap.add_argument("--steps", type = int, default = 4)
    ap.add_argument("--repeats", type = int, default = 2)
    ap.add_argument("--no-render", action = "store_true")
    ap.add_argument("--device", default = "cuda")
    ap.add_argument("--model", default = MODEL)
    args = ap.parse_args()
    obs = {"state": args.state, "python": sys.executable}
    if os.environ.get("RUNNER_TEMP"):
        os.environ.setdefault("HF_HOME", os.path.join(os.environ["RUNNER_TEMP"], "hf_home_pr20569"))
    try:
        import torch

        la, path = load_module(args.checkout, args.subdir)
        obs["module"] = path
        obs["installed"] = la.install()
        obs["torch"] = torch.__version__
        obs["hip"] = torch.version.hip
        obs["gpu"] = torch.cuda.get_device_name() if torch.cuda.is_available() else None
        dev = args.device
        dt = torch.bfloat16
        obs["stack"] = stack_check(torch, la, dev, dt)
        if args.no_render:
            obs["_skipped"] = ["render"]
        else:
            obs["render"] = render_check(torch, la, dev, dt, args.size, args.steps, args.repeats, args.model)
    except Exception as e:  # noqa: BLE001 -- recorded for the criteria
        obs["error"] = f"{type(e).__name__}: {e}"
        obs["traceback"] = traceback.format_exc()[-4000:]
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
