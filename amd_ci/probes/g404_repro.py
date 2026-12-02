#!/usr/bin/env python3
"""Standalone repro (torch + triton only): Unsloth's per-expert MoE dW kernel, dW[e] = dY_e^T X_e with one program per
(expert, n tile, k tile), launched repeatedly and checked against an fp64 reference.

Variants (each a constexpr or a launch change, everything else identical to unsloth/kernels/moe/grouped_gemm/kernels/
backward.py::_grouped_gemm_dW_per_expert_kernel without the TMA / accumulate branches):
  orig        the kernel as shipped: the expert's row range is a tl.sum over the masked m_sizes vector
  scalar      the row range is two scalar loads from a host-side exclusive prefix sum (no cross-lane reduction)
  barrier     orig plus tl.debug_barrier() after the row range is computed
  nogather    X / dY pre-gathered on the host, PERMUTE_X = PERMUTE_Y = False (no gathered loads)
Triton / HIP knobs (AMDGCN_USE_BUFFER_OPS, TRITON_HIP_USE_ASYNC_COPY, ...) come from the environment.

  python g404_repro.py --tile 64,128,64,3,8 --shape 16,512,256,4 --gemm gate_up --checks 40 --burst 100 --out r.json
JSON to --out; --dump DIR writes the compiled ttgir / llir / amdgcn.
"""
import argparse
import json
import os
import sys
import time
import traceback

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize = ["NUM_TOKENS"])
def dw_per_expert(
    x_ptr, dY_ptr, dW_ptr, m_sizes_ptr, starts_ptr, gather_indices_ptr, NUM_TOKENS,
    TOPK: tl.constexpr, NUM_EXPERTS: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr, BLOCK_SIZE_M: tl.constexpr,
    PERMUTE_X: tl.constexpr, PERMUTE_Y: tl.constexpr, EXPERTS_POW2: tl.constexpr,
    SCALAR_RANGE: tl.constexpr, BARRIER: tl.constexpr,
):
    output_dtype = dW_ptr.dtype.element_ty
    num_n_tiles = tl.cdiv(N, BLOCK_SIZE_N)
    num_k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    tiles_per_expert = num_n_tiles * num_k_tiles
    pid = tl.program_id(0)
    expert_idx = pid // tiles_per_expert
    tile_idx = pid % tiles_per_expert
    tile_n_idx = tile_idx % num_n_tiles
    tile_k_idx = tile_idx // num_n_tiles
    n_offset = tile_n_idx * BLOCK_SIZE_N
    k_offset = tile_k_idx * BLOCK_SIZE_K
    if SCALAR_RANGE:
        m_start = tl.load(starts_ptr + expert_idx).to(tl.int32)
        m_size = tl.load(m_sizes_ptr + expert_idx).to(tl.int32)
    else:
        e_range = tl.arange(0, EXPERTS_POW2)
        sizes = tl.load(m_sizes_ptr + e_range, mask = e_range < NUM_EXPERTS, other = 0).to(tl.int32)
        m_start = tl.sum(tl.where(e_range < expert_idx, sizes, 0), axis = 0)
        m_size = tl.sum(tl.where(e_range == expert_idx, sizes, 0), axis = 0)
    if BARRIER:
        tl.debug_barrier()
    m_end = m_start + m_size
    block_range_m = tl.arange(0, BLOCK_SIZE_M)
    block_range_n = tl.arange(0, BLOCK_SIZE_N)
    block_range_k = tl.arange(0, BLOCK_SIZE_K)
    n_mask = block_range_n + n_offset < N
    k_mask = block_range_k + k_offset < K
    accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_K), dtype = tl.float32)
    for tile_m in range(0, m_size, BLOCK_SIZE_M):
        rows = m_start + tile_m + block_range_m
        row_mask = rows < m_end
        rows64 = rows.to(tl.int64)
        if PERMUTE_X or PERMUTE_Y:
            token_idx = tl.load(gather_indices_ptr + rows64, mask = row_mask, other = 0).to(tl.int64)
            if PERMUTE_X:
                x_rows = token_idx // TOPK
                dY_rows = rows64
            else:
                x_rows = rows64
                dY_rows = token_idx
        else:
            x_rows = rows64
            dY_rows = rows64
        x = tl.load(x_ptr + x_rows[:, None] * K + (k_offset + block_range_k)[None, :],
                    mask = row_mask[:, None] & k_mask[None, :], other = 0.0)
        dY = tl.load(dY_ptr + dY_rows[:, None] * N + (n_offset + block_range_n)[None, :],
                     mask = row_mask[:, None] & n_mask[None, :], other = 0.0)
        if x.dtype == tl.float32:
            accumulator += tl.dot(dY.T.to(x.dtype), x, input_precision = "ieee")
        else:
            accumulator += tl.dot(dY.T.to(x.dtype), x)
    store_row_offs = expert_idx.to(tl.int64) * N + n_offset + block_range_n
    nk_mask = n_mask[:, None] & k_mask[None, :]
    tl.store(dW_ptr + store_row_offs[:, None] * K + (k_offset + block_range_k)[None, :],
             accumulator.to(output_dtype), mask = nk_mask)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--tile", required = True, help = "M,N,K,stages,warps")
    ap.add_argument("--shape", default = "16,512,256,4", help = "E,H,I,topk")
    ap.add_argument("--gemm", default = "gate_up", choices = ["gate_up", "down"])
    ap.add_argument("--tokens", type = int, default = 4096)
    ap.add_argument("--dtype", default = "bf16", choices = ["bf16", "fp32"])
    ap.add_argument("--variant", default = "orig", choices = ["orig", "scalar", "barrier", "nogather"])
    ap.add_argument("--checks", type = int, default = 40)
    ap.add_argument("--burst", type = int, default = 100)
    ap.add_argument("--checks2", type = int, default = 5)
    ap.add_argument("--dump", default = None)
    args = ap.parse_args()
    res = {"args": vars(args), "phase": "setup", "pid": os.getpid(),
           "knobs": {k: v for k, v in os.environ.items() if k.startswith(("AMDGCN_", "TRITON_HIP", "AMD_SERIALIZE",
                                                                         "HIP_LAUNCH"))}}

    def dump():
        with open(args.out, "w", encoding = "utf-8") as fh:
            json.dump(res, fh, indent = 2, default = str)

    dump()
    try:
        props = torch.cuda.get_device_properties(0)
        res["env"] = {"torch": torch.__version__, "hip": torch.version.hip, "triton": triton.__version__,
                      "arch": getattr(props, "gcnArchName", None)}
        M_, N_, K_, st, w = (int(v) for v in args.tile.split(","))
        E, H, I, topk = (int(v) for v in args.shape.split(","))
        N, K = (2 * I, H) if args.gemm == "gate_up" else (H, I)
        dt = torch.bfloat16 if args.dtype == "bf16" else torch.float32
        dev = "cuda"
        T, TT = args.tokens, args.tokens * topk
        g = torch.Generator(device = dev).manual_seed(1)
        idx = torch.randint(0, E, (T, topk), device = dev, generator = g)
        flat = idx.view(-1)
        gather = torch.argsort(flat, stable = True).to(torch.int32)
        m_sizes = torch.bincount(flat, minlength = E).to(torch.int32)
        starts_t = (torch.cumsum(m_sizes, 0) - m_sizes).to(torch.int32)
        starts = [0] + torch.cumsum(m_sizes, 0).tolist()
        gl = gather.long()
        px, py = args.gemm == "gate_up", args.gemm == "down"
        X = (torch.randn(T if px else TT, K, device = dev, generator = g) / K ** 0.25).to(dt)
        dY = torch.randn(TT, N, device = dev, generator = g).to(dt)
        if args.variant == "nogather":
            # Same math with the gathers done on the host: rows of both operands are in expert order.
            Xk = X[gl // topk].contiguous() if px else X
            dYk = dY if px else dY[gl].contiguous()
            pxk = pyk = False
        else:
            Xk, dYk, pxk, pyk = X, dY, px, py
        Xd, dYd = X.double(), dY.double()
        ref = torch.zeros(E, N, K, dtype = torch.float64, device = dev)
        for e in range(E):
            s, t_ = starts[e], starts[e + 1]
            if t_ > s:
                ref[e] = (dYd[s:t_].T @ Xd[gl[s:t_] // topk]) if px else (dYd[gl[s:t_]].T @ Xd[s:t_])
        del Xd, dYd
        rn = float(ref.norm().item())
        thr = 1e-2 if args.dtype == "bf16" else 1e-4
        grid = (E * triton.cdiv(N, N_) * triton.cdiv(K, K_),)
        compiled = {}

        def launch():
            dW = torch.empty((E, N, K), device = dev, dtype = dt)
            ck = dw_per_expert[grid](Xk, dYk, dW, m_sizes, starts_t, gather, T, TOPK = topk, NUM_EXPERTS = E, N = N,
                                     K = K, BLOCK_SIZE_N = N_, BLOCK_SIZE_K = K_, BLOCK_SIZE_M = M_, PERMUTE_X = pxk,
                                     PERMUTE_Y = pyk, EXPERTS_POW2 = triton.next_power_of_2(E),
                                     SCALAR_RANGE = args.variant == "scalar", BARRIER = args.variant == "barrier",
                                     num_warps = w, num_stages = st)
            compiled.setdefault("k", ck)
            return dW

        rels, res["bad"] = [], None
        res["phase"] = "run"
        dump()

        def check(o, tag, i):
            r = float(((o.double() - ref).norm() / rn).item())
            rels.append(r)
            if (r != r or r > thr) and res["bad"] is None:
                res["bad"] = f"{tag}{i}"
                if N % N_ == 0 and K % K_ == 0:
                    tn, tk = N // N_, K // K_
                    d = (o.double() - ref).view(E, tn, N_, tk, K_).pow(2).sum(dim = (2, 4)).sqrt()
                    rr = ref.view(E, tn, N_, tk, K_).pow(2).sum(dim = (2, 4)).sqrt().clamp_min(1e-30)
                    t = d / rr
                    badt = (t > thr) | ~torch.isfinite(t)
                    res["bad_tiles"] = int(badt.sum().item())
                    res["tiles"] = int(t.numel())
                    res["first_bad_tiles"] = badt.nonzero()[:12].tolist()

        t0 = time.time()
        check(launch(), "c", 0)
        res["first_s"] = round(time.time() - t0, 2)
        ck = compiled["k"]
        res["shared"] = getattr(ck.metadata, "shared", None)
        res["n_regs"], res["n_spills"] = getattr(ck, "n_regs", None), getattr(ck, "n_spills", None)
        if args.dump:
            os.makedirs(args.dump, exist_ok = True)
            for k, v in ck.asm.items():
                if k in ("ttgir", "llir", "amdgcn", "ttir"):
                    with open(os.path.join(args.dump, f"dw.{k}"), "w", encoding = "utf-8") as fh:
                        fh.write(v if isinstance(v, str) else v.decode("utf-8", "replace"))
        dump()
        for i in range(1, args.checks):
            o = launch()
            torch.cuda.synchronize()
            check(o, "c", i)
        for _ in range(args.burst):
            launch()
        torch.cuda.synchronize()
        for i in range(args.checks2):
            o = launch()
            torch.cuda.synchronize()
            check(o, "b", i)
        res.update(n_checked = len(rels), max_rel = max(rels), n_bad = sum(1 for r in rels if r != r or r > thr),
                   rel_head = rels[:8], status = "bad" if res["bad"] else "ok")
        res["phase"] = "done"
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:1500]
        res["traceback"] = traceback.format_exc()[-3000:]
        res["status"] = "error"
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
