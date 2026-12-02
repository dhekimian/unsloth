#!/usr/bin/env python3
"""G385: MoE grouped GEMM fallback tiles at num_warps 4 vs 8 on gfx1151. Observes only; JSON to --out.

For each shape and fallback source (heuristic = UNSLOTH_MOE_DISABLE_AUTOTUNE, default = failed auto-tune), the tiles the
checkout picks are fitted per GEMM (gate_up N 2I K H, down N H K I) and every kernel (fwd, dX, dW) is launched at
num_warps 8 and 4 with the same tile. Each run: rel L2 vs an fp64 reference, max |w4 - w8|, and do_bench medians in
interleaved rounds (w8a, w4a, w8b, w4b), so w8a vs w8b is the A/A noise.
"""
import argparse
import json
import sys
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--shapes", default = "16,512,256,4;128,2048,768,8")
    ap.add_argument("--tokens", type = int, default = 4096)
    ap.add_argument("--rounds", type = int, default = 3)
    ap.add_argument("--sources", default = "heuristic,default")
    ap.add_argument("--kinds", default = "fwd,dX,dW")
    args = ap.parse_args()
    res = {"phase": "import", "runs": []}

    def dump():
        with open(args.out, "w", encoding = "utf-8") as fh:
            json.dump(res, fh, indent = 2, default = str)

    dump()
    try:
        import unsloth  # noqa: F401
        import torch
        import triton
        from unsloth.kernels.moe import autotune_cache as ac
        from unsloth.kernels.moe.grouped_gemm import interface as gi

        props = torch.cuda.get_device_properties(0)
        res["env"] = {"torch": torch.__version__, "hip": torch.version.hip, "triton": triton.__version__,
                      "device": torch.cuda.get_device_name(0), "arch": getattr(props, "gcnArchName", None),
                      "unsloth": unsloth.__file__}
        bf16 = torch.bfloat16
        dev = "cuda"
        for shape in args.shapes.split(";"):
            E, H, I, topk = (int(v) for v in shape.split(","))
            T = args.tokens
            TT = T * topk
            g = torch.Generator(device = dev).manual_seed(1)
            idx = torch.randint(0, E, (T, topk), device = dev, generator = g)
            flat = idx.view(-1)
            gather = torch.argsort(flat, stable = True).to(torch.int32)
            m_sizes = torch.bincount(flat, minlength = E).to(torch.int32)
            tok = gather.long() // topk
            starts = [0] + torch.cumsum(m_sizes, 0).tolist()
            for gname, (N, K) in (("gate_up", (2 * I, H)), ("down", (H, I))):
                res["phase"] = f"{shape} {gname}"
                dump()
                X = (torch.randn(T, K, device = dev, generator = g) / K ** 0.25).to(bf16)
                W = (torch.randn(E, N, K, device = dev, generator = g) / K ** 0.25).to(bf16)
                dY = torch.randn(TT, N, device = dev, generator = g).to(bf16)
                Xd, Wd, dYd = X.double(), W.double(), dY.double()
                ref = {"fwd": torch.empty(TT, N, dtype = torch.float64, device = dev),
                       "dX": torch.zeros(TT, K, dtype = torch.float64, device = dev),
                       "dW": torch.zeros(E, N, K, dtype = torch.float64, device = dev)}
                for e in range(E):
                    s, t_ = starts[e], starts[e + 1]
                    if t_ > s:
                        ref["fwd"][s:t_] = Xd[tok[s:t_]] @ Wd[e].T
                        ref["dX"][gather[s:t_].long()] = dYd[s:t_] @ Wd[e]
                        ref["dW"][e] = dYd[s:t_].T @ Xd[tok[s:t_]]
                del Xd, Wd, dYd
                for source in args.sources.split(","):
                    fn = ac._get_heuristic_configs if source == "heuristic" else ac._get_default_configs
                    picked = fn(n_dim = 2 * I, k_dim = H, dtype = bf16)
                    fitted = ac._fit_configs_to_dims(tuple(type(c)(**c.__dict__) for c in picked), N, K)
                    for kind, cfg in zip(("fwd", "dX", "dW"), fitted):
                        if kind not in args.kinds.split(","):
                            continue
                        c = cfg

                        def call(w, kind = kind, c = c):
                            kw = dict(BLOCK_SIZE_M = c.BLOCK_SIZE_M, BLOCK_SIZE_N = c.BLOCK_SIZE_N,
                                      BLOCK_SIZE_K = c.BLOCK_SIZE_K, num_warps = w, num_stages = c.num_stages)
                            if kind == "fwd":
                                return gi._grouped_gemm_forward_impl(X, W, topk, m_sizes, gather, permute_x = True, **kw)
                            if kind == "dX":
                                return gi._grouped_gemm_dX_impl(dY, W, gather, m_sizes, topk, permute_x = True, **kw)
                            return gi._grouped_gemm_dW_impl(X, dY, m_sizes, gather, topk, permute_x = True, **kw)

                        rec = {"shape": shape, "gemm": gname, "N": N, "K": K, "source": source, "kind": kind,
                               "tile": dict(c.__dict__), "picked_warps": c.num_warps}
                        try:
                            outs = {}
                            for w in (8, 4):
                                o = call(w)
                                torch.cuda.synchronize()
                                a = o.double()
                                if kind == "dX" and a.numel() == TT * K:
                                    a = a.view(TT, K)
                                rec[f"rel_l2_w{w}"] = float(((a - ref[kind]).norm() / ref[kind].norm()).item())
                                rec[f"finite_w{w}"] = bool(torch.isfinite(a).all())
                                outs[w] = o
                            rec["max_abs_w4_vs_w8"] = float((outs[4].float() - outs[8].float()).abs().max().item())
                            rec["bitwise_w4_eq_w8"] = bool(torch.equal(outs[4], outs[8]))
                            del outs
                            ms = {"w8a": [], "w4a": [], "w8b": [], "w4b": []}
                            for _ in range(args.rounds):
                                for lab in ms:
                                    w = int(lab[1])
                                    ms[lab].append(float(triton.testing.do_bench(lambda: call(w), warmup = 25, rep = 200,
                                                                                 return_mode = "median")))
                            rec["ms"] = ms
                        except Exception as e:  # noqa: BLE001
                            rec["error"] = f"{type(e).__name__}: {e}"[:600]
                        res["runs"].append(rec)
                        dump()
                del X, W, dY, ref
                torch.cuda.empty_cache()
        res["phase"] = "done"
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:1500]
        res["traceback"] = traceback.format_exc()[-4000:]
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
