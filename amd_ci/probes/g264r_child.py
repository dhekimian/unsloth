"""Child: real prepare_model_for_training on tiny random Qwen3 models, LoRA -> full finetune -> LoRA in one process."""
import argparse, json, os, sys
ap = argparse.ArgumentParser(); ap.add_argument("--out", required = True); a = ap.parse_args()
rec = {"stage": "start"}
def dump():
    open(a.out, "w", encoding = "utf-8").write(json.dumps(rec, indent = 2, default = str))
try:
    import torch, unsloth_zoo
    from unsloth_zoo.training_utils import prepare_model_for_training
    from transformers import Qwen3Config, Qwen3ForCausalLM
    pref = lambda: str(torch.backends.cuda.preferred_blas_library())
    rec.update(zoo_file = unsloth_zoo.__file__, torch = torch.__version__, hip = torch.version.hip,
               arch = torch.cuda.get_device_properties(0).gcnArchName, pref_after_import = pref())
    cfg = Qwen3Config(vocab_size = 512, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
                      num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16)
    seq = []
    for full in (False, True, False):
        m = Qwen3ForCausalLM(cfg).to("cuda", torch.bfloat16)
        prepare_model_for_training(m, use_gradient_checkpointing = False, full_finetuning = full)
        x = torch.randint(0, 512, (2, 64), device = "cuda")
        loss = m(input_ids = x, labels = x).loss
        seq.append({"full_finetuning": full, "pref": pref(), "loss_finite": bool(torch.isfinite(loss))})
        rec["seq"] = seq; dump()
    rec["stage"] = "done"
except Exception as e:
    import traceback; rec["error"] = repr(e); rec["tb"] = traceback.format_exc()[-3000:]
dump()
