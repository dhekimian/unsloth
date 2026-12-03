# Runs inside one arm's process (PYTHONPATH = that arm's tree). Modes: dump (finite-input outputs for the bitwise
# A/B, kernel variant counts, spills), neginf (masked-bias entropy vs fp64), compile (fullgraph breaks + drift), time.
import json, os, sys, time, types

ARM_ROOT, MODE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
# Load only unsloth_zoo.fused_losses.fused_linear (stub parent packages: no transformers / unsloth import chain).
for name, sub in (("unsloth_zoo", "unsloth_zoo"), ("unsloth_zoo.fused_losses", "unsloth_zoo/fused_losses")):
    m = types.ModuleType(name)
    m.__path__ = [os.path.join(ARM_ROOT, sub)]
    sys.modules[name] = m
import torch
import unsloth_zoo.fused_losses.fused_linear as fl

print(f"[{MODE}] fused_linear __file__ = {fl.__file__}", flush = True)
assert fl.__file__.startswith(ARM_ROOT), fl.__file__
dev = torch.device("cuda")
cap = torch.cuda.get_device_capability()
HALF = [torch.float16] + ([torch.bfloat16] if cap[0] >= 8 else [])
NEG = float("-inf")


def make(dtype, N, H, V, seed, train_head, with_bias):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(N, H, generator = g).to(dev, dtype).requires_grad_(True)
    w = (torch.randn(V, H, generator = g) * H**-0.5 * 2).to(dev, dtype).requires_grad_(train_head)
    b = (torch.randn(V, generator = g) * 0.1).to(dev, dtype).requires_grad_(train_head) if with_bias else None
    t = torch.randint(0, V, (N,), generator = g).to(dev)
    return h, w, b, t


def kernels():
    return {k: getattr(fl, k) for k in dir(fl) if k.startswith("_fl_") and hasattr(getattr(fl, k), "device_caches")}


def variant_census():
    out = {}
    for name, k in kernels().items():
        n = 0
        spills = []
        for d, cache in k.device_caches.items():
            for ck in cache[0].values():
                n += 1
                try:
                    if hasattr(ck, "_init_handles"):
                        ck._init_handles()
                    spills.append(int(getattr(ck, "n_spills", -1)))
                except Exception as e:  # noqa
                    spills.append(-2)
        if n:
            out[name] = {"variants": n, "spills": spills}
    return out


if MODE == "dump":
    res = {}
    cases = []
    for dtype in [torch.float32] + HALF:
        for (N, H, V, split) in [(45, 64, 4103, None), (45, 64, 4103, 512), (64, 128, 151936, None)]:
            for T, capv in [(1.0, 0.0), (0.7, 30.0)]:
                for train_head, with_bias in [(False, False), (False, True), (True, True)]:
                    cases.append((dtype, N, H, V, split, T, capv, train_head, with_bias))
    default_split = fl._SPLIT_COLS
    for i, (dtype, N, H, V, split, T, capv, train_head, with_bias) in enumerate(cases):
        fl._SPLIT_COLS = default_split if split is None else split
        h, w, b, t = make(dtype, N, H, V, i, train_head, with_bias)
        mask = torch.ones(N, dtype = torch.bool, device = dev)
        mask[::5] = False
        lp, ent, mean, lssp, top1 = fl.fused_linear_logprobs(
            h, w, t, bias = b, mask = mask, temperature = T, logit_softcapping = capv, return_entropy = True,
            return_mean_logits = True, return_log_sum_sq_probs = True, return_is_top1 = True, rows_per_chunk = 16)
        coef = torch.randn(N, generator = torch.Generator().manual_seed(100 + i)).to(dev)
        (lp.sum() + (ent * coef).sum()).backward()
        tag = f"lp_{i}"
        res[tag + "_out"] = [x.detach().cpu() for x in (lp, ent, mean, lssp, top1)]
        res[tag + "_grad"] = [x.grad.detach().cpu() for x in (h, w, b) if x is not None and x.grad is not None]
        for x in (h, w, b):
            if x is not None:
                x.grad = None
        # Frozen-head entropy without gradient (no-grad pass) and the fused CE (same forward kernels, no entropy).
        with torch.no_grad():
            nl = fl.fused_linear_logprobs(h, w, t, bias = b, mask = mask, temperature = T, logit_softcapping = capv,
                                          return_entropy = True, rows_per_chunk = 16)
        res[tag + "_nograd"] = [x.cpu() for x in nl]
        tt = t.clone()
        tt[::5] = -100
        loss = fl.fused_linear_cross_entropy(h, w, b, tt, divisor = N, label_smoothing = 0.1 if i % 2 else 0.0,
                                             logit_softcapping = capv, rows_per_chunk = 16)
        loss.backward()
        res[f"ce_{i}"] = [loss.detach().cpu()] + [x.grad.detach().cpu() for x in (h, w, b) if x is not None and x.grad is not None]
        res[f"case_{i}"] = str((str(dtype), N, H, V, split, T, capv, train_head, with_bias))
    torch.save(res, OUT + ".pt")
    census = variant_census()
    json.dump({"census": census, "calls": dict(fl.CALLS), "n_cases": len(cases)}, open(OUT + ".json", "w"), indent = 1)
    print("census", json.dumps(census), "calls", dict(fl.CALLS), flush = True)

elif MODE == "neginf":
    out = {}
    for dtype in [torch.float32] + HALF:
        for split in (0, 512, 16384):
            for train_head in (False, True):
                fl._SPLIT_COLS = split
                N, H, V = 37, 64, 151936 if split == 16384 else 4103
                h, w, b0, t = make(dtype, N, H, V, 7, train_head, True)
                b = b0.detach().float().clone()
                b[10:1100] = NEG
                b[torch.arange(1200, V, 7)] = NEG
                if split:
                    b[split:2 * split] = NEG
                b[-300:] = NEG
                b = b.to(dtype)
                kc = torch.isfinite(b).nonzero()[:, 0]
                t = kc[torch.randint(0, kc.numel(), (N,), generator = torch.Generator().manual_seed(3)).to(dev)]
                lp, ent = fl.fused_linear_logprobs(h, w, t, bias = b, temperature = 0.9, return_entropy = True,
                                                   rows_per_chunk = 8)
                coef = torch.randn(N, generator = torch.Generator().manual_seed(4)).to(dev)
                (lp.sum() + (ent * coef).sum()).backward()
                hd = h.detach().double().requires_grad_(True)
                z = hd @ w.detach().double().t() + b.double()
                lps = (z / 0.9).log_softmax(-1)
                keep = torch.isfinite(z)
                l0 = torch.where(keep, lps, torch.zeros_like(lps))
                re = -(l0.exp() * l0).sum(-1)
                rl = lps.gather(-1, t[:, None])[:, 0]
                (rl.sum() + (re * coef.double()).sum()).backward()
                key = f"{str(dtype)}_split{split}_train{train_head}"
                gw_masked = None
                if train_head:
                    gw_masked = float(w.grad[~torch.isfinite(b)].abs().max())
                out[key] = {
                    "ent_nan": int(torch.isnan(ent).sum()), "lp_nan": int(torch.isnan(lp).sum()),
                    "hgrad_nan": int(torch.isnan(h.grad).sum()),
                    "ent_maxerr": float((ent.double() - re).abs().max()),
                    "lp_maxerr": float((lp.double() - rl).abs().max()),
                    "hgrad_maxerr": float((h.grad.double() - hd.grad).abs().max()),
                    "hgrad_scale": float(hd.grad.abs().max()),
                    "wgrad_masked_absmax": gw_masked,
                    "wgrad_nan": int(torch.isnan(w.grad).sum()) if train_head else None,
                }
                print(key, out[key], flush = True)
    out["_calls"] = dict(fl.CALLS)
    out["_device"] = {"name": torch.cuda.get_device_name(), "hip": torch.version.hip,
                      "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)}
    json.dump(out, open(OUT + ".json", "w"), indent = 1)

elif MODE == "compile":
    import torch._dynamo
    from torch._dynamo.utils import counters
    dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
    res = {}
    for masked in (False, True):
        h, w, b, t = make(dtype, 64, 128, 4103, 11, False, True)
        b = b.detach().clone()
        if masked:
            b[10:1100] = NEG
            b[-5:] = NEG
            kc = torch.isfinite(b).nonzero()[:, 0]
            t = kc[torch.randint(0, kc.numel(), (64,), generator = torch.Generator().manual_seed(3)).to(dev)]

        def f(h, w, b, t):
            lp, ent = fl.fused_linear_logprobs(h, w, t, bias = b, temperature = 0.8, return_entropy = True,
                                               rows_per_chunk = 16)
            return lp.sum() + 0.01 * ent.sum(), ent

        h2 = h.detach().clone().requires_grad_(True)
        le, ee = f(h, w, b, t)
        le.backward()
        torch._dynamo.reset()
        counters.clear()
        cf = torch.compile(f, fullgraph = True)
        lc, ec = cf(h2, w, b, t)
        lc.backward()
        res[f"masked{masked}"] = {
            "graph_breaks": sum(counters["graph_break"].values()),
            "fwd_equal": bool(torch.equal(ee, ec)), "grad_equal": bool(torch.equal(h.grad, h2.grad)),
            "ent_finite": bool(torch.isfinite(ec).all()), "grad_finite": bool(torch.isfinite(h2.grad).all()),
        }
        print(res, flush = True)
    json.dump(res, open(OUT + ".json", "w"), indent = 1)

elif MODE == "time":
    # GRPO's fused policy log-prob + entropy op at Qwen3-0.6B shape: fwd + bwd, frozen head, rows = 4 x 1024 tokens.
    dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
    N, H, V = 4096, 1024, 151936
    h, w, b, t = make(dtype, N, H, V, 0, False, False)
    w.requires_grad_(False)

    def step():
        lp, ent = fl.fused_linear_logprobs(h, w, t, temperature = 0.9, return_entropy = True)
        (lp.sum() - 0.01 * ent.sum()).backward()
        h.grad = None

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    ts = []
    for _ in range(int(os.environ.get("REPS", "10"))):
        s = time.perf_counter()
        step()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - s)
    ts.sort()
    r = {"median_ms": 1000 * ts[len(ts) // 2], "min_ms": 1000 * ts[0], "free_mib": torch.cuda.mem_get_info()[0] // 2**20}
    print(r, flush = True)
    json.dump(r, open(OUT + ".json", "w"))
