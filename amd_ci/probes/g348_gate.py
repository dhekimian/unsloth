#!/usr/bin/env python3
"""G348 X66 correctness gate: Triton expert-bank transpose vs ATen copy on the unsloth_triton MoE path.

Per mode (frozen experts / full FT / LoRA folded into the bank) and arm (UNSLOTH_MOE_TRITON_TRANSPOSE 0 vs 1):
fwd, dX, dW, dA, dB through forward_triton_grouped_gemm with the real unsloth Triton grouped GEMM; arms compared bit for
bit and each against an fp64 oracle. Plus engagement counts, int64 offsets, operand device, compile, negative control.
"""
import argparse
import json
import os
import sys
import traceback

os.environ.setdefault("UNSLOTH_MOE_BACKEND", "unsloth_triton")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--big", type = int, default = 1)
    ap.add_argument("--parts", default = "kernel,int64,device,compile,moe")
    ap.add_argument("--dims", default = "small,real")
    ap.add_argument("--arms", default = "0,1")
    args = ap.parse_args()
    res = {"checks": {}, "fail": [], "args": vars(args)}
    parts, arm_list = set(args.parts.split(",")), args.arms.split(",")
    DIMS = {"small": (512, 256, 16, 4, 512), "real": (2048, 768, 128, 8, 1024)}

    def rec(name, ok, **kw):
        res["checks"][name] = {"ok": bool(ok), **kw}
        if not ok:
            res["fail"].append(name)

    try:
        import unsloth  # noqa: F401
        import torch
        import torch.nn.functional as F
        import unsloth_zoo
        from unsloth_zoo.temporary_patches import moe_weight_transpose as mwt
        from unsloth_zoo.temporary_patches.moe_utils import forward_triton_grouped_gemm, select_moe_backend
        from transformers.models.qwen3_vl_moe import modeling_qwen3_vl_moe as m
        import unsloth.kernels.moe.grouped_gemm.interface as gi
        res["env"] = {"torch": torch.__version__, "hip": torch.version.hip, "dev": torch.cuda.get_device_name(0),
                      "zoo": unsloth_zoo.__file__, "unsloth": unsloth.__file__, "gi": gi.__file__,
                      "backend": select_moe_backend(), "ndev": torch.cuda.device_count()}
        stats = mwt.MOE_WEIGHT_TRANSPOSE_STATS

        def reset():
            for k in stats:
                stats[k] = 0

        # 1. kernel vs ATen, dtypes x shapes, bitwise
        if "kernel" in parts:
            os.environ["UNSLOTH_MOE_TRITON_TRANSPOSE"] = "1"
            bad = []
            for dt in (torch.bfloat16, torch.float16, torch.float32):
                for shp in ((128, 2048, 1536), (128, 768, 2048), (3, 48, 80), (2, 17, 33), (5, 3, 64), (1, 4096, 16)):
                    w = torch.randn(*shp, device = "cuda").to(dt)
                    reset()
                    o = mwt.transpose_expert_bank(w)
                    if not (torch.equal(o, w.transpose(-2, -1).contiguous()) and o.is_contiguous()
                            and stats["triton"] == 1):
                        bad.append([str(dt), shp, dict(stats)])
            rec("kernel_bitwise_dtypes_shapes", not bad, bad = bad)

        # 2. int64 offsets: one bank of > 2**31 elements
        if "int64" in parts and args.big:
            if args.big:
                E, R, C = 2, 32768, 33000
                w = torch.empty(E, R, C, device = "cuda", dtype = torch.bfloat16)
                w.normal_()
                reset()
                o = mwt.transpose_expert_bank(w)
                ok = stats["triton"] == 1
                # compare the last expert's tail (offsets past 2**31) and the whole tensor
                ok = ok and torch.equal(o[-1, -64:, -64:], w[-1, -64:, -64:].transpose(-2, -1))
                ok = ok and bool((o == w.transpose(-2, -1)).all())
                rec("int64_offsets", ok, numel = E * R * C, over_2_31 = E * R * C > 2 ** 31)
                del w, o
                torch.cuda.empty_cache()

        # 3. operand device: bank on the last GPU while the current device is 0
        if "device" in parts:
            nd = torch.cuda.device_count()
            if nd >= 2:
                torch.cuda.set_device(0)
                w = torch.randn(4, 64, 96, device = f"cuda:{nd - 1}", dtype = torch.bfloat16)
                reset()
                o = mwt.transpose_expert_bank(w)
                rec("operand_device", o.device == w.device and torch.equal(o, w.transpose(-2, -1).contiguous())
                    and stats["triton"] == 1, device = str(o.device))
            else:
                res["checks"]["operand_device"] = {"ok": None, "skipped": "one GPU visible"}

        # 4. compile: traced call takes the ATen copy, no graph break, same values
        if "compile" in parts:
            torch._dynamo.reset()
            from torch._dynamo.utils import counters
            counters.clear()
            w = torch.randn(4, 64, 96, device = "cuda", dtype = torch.bfloat16)
            f = torch.compile(lambda t: mwt.transpose_expert_bank(t) * 1, fullgraph = True)
            rec("compile_fullgraph", torch.equal(f(w), w.transpose(-2, -1).contiguous()),
                graph_breaks = sum(counters["graph_break"].values()))

        # 5. MoE oracle through forward_triton_grouped_gemm
        def build(H, I, E):
            cfg = m.Qwen3VLMoeTextConfig(hidden_size = H, moe_intermediate_size = I, num_experts = E,
                                         num_experts_per_tok = 8, intermediate_size = 4 * H, num_hidden_layers = 1,
                                         num_attention_heads = 4, num_key_value_heads = 2, head_dim = 64,
                                         vocab_size = 128)
            ex = m.Qwen3VLMoeTextExperts(cfg).to("cuda", torch.bfloat16)
            return ex

        def oracle(x, gu, dn, idx, wts):
            x, gu, dn, wts = x.double(), gu.double(), dn.double(), wts.double()
            out = torch.zeros_like(x)
            for e in range(gu.shape[0]):
                tok, k = torch.where(idx == e)
                if tok.numel() == 0:
                    continue
                h = x[tok] @ gu[e]
                g, u = h.chunk(2, dim = -1)
                out = out.index_add(0, tok, wts[tok, k, None] * ((F.silu(g) * u) @ dn[e]))
            return out

        moe_rows = []
        for (H, I, E, K, T) in ([DIMS[d] for d in args.dims.split(",")] if "moe" in parts else []):
            g = torch.Generator(device = "cuda").manual_seed(0)
            gu0 = torch.randn(E, H, 2 * I, device = "cuda", generator = g).mul_(0.02).bfloat16()
            dn0 = torch.randn(E, I, H, device = "cuda", generator = g).mul_(0.02).bfloat16()
            x0 = torch.randn(T, H, device = "cuda", generator = g).bfloat16()
            logits = torch.randn(T, E, device = "cuda", generator = g)
            wts0, idx = torch.topk(logits.softmax(-1), K, dim = -1)
            wts0 = (wts0 / wts0.sum(-1, keepdim = True)).bfloat16()
            gy = torch.randn(T, H, device = "cuda", generator = g).bfloat16()
            r = 8
            A_gu = (torch.randn(E, H, r, device = "cuda", generator = g) * 0.05).bfloat16()
            B_gu = (torch.randn(E, r, 2 * I, device = "cuda", generator = g) * 0.05).bfloat16()
            A_dn = (torch.randn(E, I, r, device = "cuda", generator = g) * 0.05).bfloat16()
            B_dn = (torch.randn(E, r, H, device = "cuda", generator = g) * 0.05).bfloat16()
            for mode in ("frozen", "full", "lora"):
                arms = {}
                for arm in arm_list:
                    os.environ["UNSLOTH_MOE_TRITON_TRANSPOSE"] = arm
                    ex = build(H, I, E)
                    ex.num_experts = E
                    lora = {}
                    if mode == "lora":
                        del ex._parameters["gate_up_proj"], ex._parameters["down_proj"]
                        for n in ("A_gu", "B_gu", "A_dn", "B_dn"):
                            lora[n] = locals()[n].clone().requires_grad_(True)
                        ex.gate_up_proj = gu0 + torch.bmm(lora["A_gu"], lora["B_gu"])
                        ex.down_proj = dn0 + torch.bmm(lora["A_dn"], lora["B_dn"])
                    else:
                        with torch.no_grad():
                            ex.gate_up_proj.copy_(gu0)
                            ex.down_proj.copy_(dn0)
                        ex.gate_up_proj.requires_grad_(mode == "full")
                        ex.down_proj.requires_grad_(mode == "full")
                    x = x0.clone().requires_grad_(True)
                    reset()
                    y = forward_triton_grouped_gemm(ex, x, idx, wts0)
                    y.backward(gy)
                    torch.cuda.synchronize()
                    out = {"y": y.detach(), "dx": x.grad, "stats": dict(stats)}
                    if mode == "full":
                        out["dgu"], out["ddn"] = ex.gate_up_proj.grad, ex.down_proj.grad
                        out["strides"] = [list(ex.gate_up_proj.grad.stride()), list(ex.down_proj.grad.stride())]
                    if mode == "lora":
                        for n, t in lora.items():
                            out["d" + n] = t.grad
                    arms[arm] = out
                # fp64 oracle (fwd + autograd in fp64)
                xr = x0.double().requires_grad_(True)
                gur = gu0.double().requires_grad_(mode == "full")
                dnr = dn0.double().requires_grad_(mode == "full")
                lr = {}
                if mode == "lora":
                    for n in ("A_gu", "B_gu", "A_dn", "B_dn"):
                        lr[n] = locals()[n].double().requires_grad_(True)
                    gue = gur + torch.bmm(lr["A_gu"], lr["B_gu"])
                    dne = dnr + torch.bmm(lr["A_dn"], lr["B_dn"])
                else:
                    gue, dne = gur, dnr
                yr = oracle(xr, gue, dne, idx, wts0)
                yr.backward(gy.double())
                ref = {"y": yr.detach(), "dx": xr.grad}
                if mode == "full":
                    ref["dgu"], ref["ddn"] = gur.grad, dnr.grad
                if mode == "lora":
                    for n, t in lr.items():
                        ref["d" + n] = t.grad
                row = {"H": H, "I": I, "E": E, "K": K, "T": T, "mode": mode, "tensors": {}}
                if mode == "full" and len(arm_list) == 2:
                    row["grad_strides_equal"] = arms["0"]["strides"] == arms["1"]["strides"]
                allbit = True
                for key, rt in ref.items():
                    row["tensors"][key] = t = {"ref_absmax": rt.abs().max().item()}
                    for arm in arm_list:
                        a = arms[arm][key]
                        t[f"max_abs_{arm}"] = (a.double() - rt).abs().max().item()
                        t[f"rel_l2_{arm}"] = ((a.double() - rt).norm() / rt.norm()).item()
                    if len(arm_list) == 2:
                        a0, a1 = arms["0"][key], arms["1"][key]
                        t["bitwise_equal"] = bit = torch.equal(a0, a1)
                        t["neg_control_differs"] = not torch.equal((a1.double() * (1 + 2 ** -7)).to(a1.dtype), a0)
                        allbit &= bit and t["neg_control_differs"]
                ok_eng = True
                if "0" in arms:
                    row["stats_off"] = arms["0"]["stats"]
                    ok_eng &= row["stats_off"]["triton"] == 0
                if "1" in arms:
                    row["stats_on"] = arms["1"]["stats"]
                    ok_eng &= row["stats_on"]["triton"] == 2
                row["engaged"] = ok_eng
                row["all_bitwise"] = allbit
                moe_rows.append(row)
                rec(f"moe_{H}_{mode}_arms{''.join(arm_list)}", allbit and ok_eng and row.get("grad_strides_equal", True)
                    and all(v[f"rel_l2_{a}"] < 2e-2 for v in row["tensors"].values() for a in arm_list))
        res["moe"] = moe_rows
        res["verdict"] = "PASS" if not res["fail"] else "FAIL"
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:3000]
        res["traceback"] = traceback.format_exc()[-5000:]
        res["verdict"] = "ERROR"
    with open(args.out, "w", encoding = "utf-8") as fh:
        json.dump(res, fh, indent = 2, default = str)
    print("VERDICT", res["verdict"], res["fail"])
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
