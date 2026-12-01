#!/usr/bin/env python3
"""Block swap on ROCm (from_pretrained(offload_layers = N)): a few Qwen3-0.6B LoRA steps, losses and host-resident
parameters. argv: OUT MODEL_DIR OFFLOAD_LAYERS. Run with UNSLOTH_FORCE_UMA=0 on the APU so the loader streams.
Observes only."""
import json, sys

out, model_dir, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
res = {"offload_layers": n}
try:
    from unsloth import FastLanguageModel
    import torch
    model, tok = FastLanguageModel.from_pretrained(model_dir, max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False, local_files_only = True, offload_layers = n)
    model = FastLanguageModel.get_peft_model(
        model, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none", random_state = 3407,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing = "unsloth")
    res["host_params"] = sum(p.numel() for p in model.parameters() if p.device.type == "cpu")
    res["gpu_params"] = sum(p.numel() for p in model.parameters() if p.device.type == "cuda")
    g = torch.Generator().manual_seed(0)
    data = torch.randint(100, 30000, (8, 1, 256), generator = g)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-4)
    model.train()
    losses = []
    for i in range(8):
        x = data[i].to("cuda")
        loss = model(input_ids = x, labels = x).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(loss.detach()))
    res["losses"] = losses
    res["host_params_after"] = sum(p.numel() for p in model.parameters() if p.device.type == "cpu")
except Exception as e:  # noqa: BLE001
    import traceback
    res["error"] = f"{type(e).__name__}: {e}"
    res["traceback"] = traceback.format_exc()[-4000:]
open(out, "w", encoding = "utf-8").write(json.dumps(res, indent = 2))
