"""G564 kernel probe: zoo's Triton grouped GEMM (generic_grouped_mm, the kernel the "many"/"few" classes route to) vs
the per-expert loop gfx1151 runs today, both against an fp32 per-expert reference; forward (x @ W[e]) and dX
(g @ W[e]^T, a strided view as backward passes it). Also the routing: GENERIC_CALLS before/after one
_grouped_mm_with_backward_fix call under the current env. Writes JSON to --out.
--shapes "E,K,N,M;..." (M = total routed rows)."""
import argparse, json, os, sys, time
ap = argparse.ArgumentParser()
ap.add_argument("--shapes", default="128,2048,1536,32768;128,768,2048,32768;512,2048,1024,20480;64,2048,1408,8192")
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--out", required=True)
args = ap.parse_args()
import torch
from unsloth_zoo.temporary_patches import moe_utils as mu
from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg

dev = torch.device("cuda", 0)
R = {"torch": torch.__version__, "hip": torch.version.hip, "platform": sys.platform, "zoo_file": mu.__file__,
     "cap": list(torch.cuda.get_device_capability(0)), "name": torch.cuda.get_device_name(0),
     "triton_available": bool(mg.triton_grouped_available(dev)), "env": {k: v for k, v in os.environ.items() if "UNSLOTH" in k},
     "cases": []}
R["policy"] = {k: mu._triton_grouped_mm_policy(0, k, os.environ.get("UNSLOTH_MOE_GROUPED_TRITON"), None, None)
               for k in ("lora", "many", "few", "dw", "dw_few")}


def counts_for(E, M, g):
    w = torch.rand(E, generator=g) ** 3
    w[torch.randperm(E, generator=g)[: max(1, E // 16)]] = 0  # some idle experts
    c = torch.floor(w / w.sum() * M).long()
    c[int(torch.argmax(w))] += M - int(c.sum())
    return c


def timed(fn):
    fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(args.reps):
        torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    ts.sort()
    return round(1000 * ts[len(ts) // 2], 3)


ok_all = True
for spec in args.shapes.split(";"):
    E, K, N, M = map(int, spec.split(","))
    g = torch.Generator().manual_seed(E * 7 + K + N + M)
    cnt = counts_for(E, M, g)
    offs = torch.cumsum(cnt, 0).to(torch.int32).to(dev)
    x = torch.randn(M, K, generator=g).to(dev, torch.bfloat16)
    w = (torch.randn(E, K, N, generator=g) * K ** -0.5).to(dev, torch.bfloat16)
    gy = torch.randn(M, N, generator=g).to(dev, torch.bfloat16)
    case = {"E": E, "K": K, "N": N, "M": M, "rows_per_expert_mean": M / E, "rows_max": int(cnt.max())}
    for name, a, b in (("fwd", x, w), ("dX", gy, w.transpose(-2, -1))):
        ends = offs.tolist(); s = 0
        ref = torch.empty(a.shape[0], b.shape[-1], device=dev, dtype=torch.float32)
        for e in range(E):
            ref[s:ends[e]] = a[s:ends[e]].float() @ b[e].float(); s = ends[e]
        tri = mg.generic_grouped_mm(a.contiguous(), b, offs)
        loop = mu._grouped_matmul_loop(a.contiguous(), b, offs)
        scale = float(ref.abs().max())
        et = float((tri.float() - ref).abs().max()); el = float((loop.float() - ref).abs().max())
        mt = float((tri.float() - ref).abs().mean()); ml = float((loop.float() - ref).abs().mean())
        ulp = 2 * torch.finfo(torch.bfloat16).eps * scale
        ok = bool(torch.isfinite(tri).all()) and et <= max(1.5 * el, ulp) and mt <= 1.5 * ml + 1e-6
        ok_all &= ok
        case[name] = {"triton_max_abs": et, "loop_max_abs": el, "triton_mean_abs": mt, "loop_mean_abs": ml, "ref_absmax": scale,
                      "ok": ok, "ms_triton": timed(lambda: mg.generic_grouped_mm(a.contiguous(), b, offs)),
                      "ms_loop": timed(lambda: mu._grouped_matmul_loop(a.contiguous(), b, offs))}
        case[name]["speedup"] = round(case[name]["ms_loop"] / case[name]["ms_triton"], 3)
    # Negative control: a perturbed Triton output must fail the same bound.
    pert = tri.float() * (1 + 2 ** -6)
    case["neg_control_fails"] = bool(float((pert - ref).abs().max()) > max(1.5 * el, 2 * torch.finfo(torch.bfloat16).eps * scale))
    before = dict(mg.GENERIC_CALLS)
    with torch.no_grad():
        mu._grouped_mm_with_backward_fix(x, w, offs)
    case["routing_gemm_calls"] = mg.GENERIC_CALLS["gemm"] - before["gemm"]
    case["routing_kind"] = mu._triton_grouped_mm_kind(K, N, E)
    R["cases"].append(case)
    print(json.dumps(case), flush=True)
    del x, w, gy, ref, tri, loop
    torch.cuda.empty_cache()
R["all_ok"] = ok_all
json.dump(R, open(args.out, "w", encoding="utf-8"), indent=1)
print("KPROBE", json.dumps({"all_ok": ok_all, "policy": R["policy"], "triton_available": R["triton_available"]}))
