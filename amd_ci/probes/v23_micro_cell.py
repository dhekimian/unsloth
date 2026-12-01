#!/usr/bin/env python3
"""Eager RMSNorm / LayerNorm launch cost and output bytes at one state (run with the checkout on PYTHONPATH).
Writes JSON to argv[1]. Observes only."""
import hashlib, json, statistics, sys, time

out_path = sys.argv[1]
res = {}
try:
    import torch
    import unsloth  # noqa: F401  (the package import the kernels need)
    from unsloth.kernels import layernorm, rms_layernorm, triton_launch

    res["fast_enabled"] = bool(triton_launch._ENABLED)
    res["hip"] = torch.version.hip

    class Counting(dict):
        hits = 0

        def get(self, key, default = None):
            v = super().get(key, default)
            if v is not None:
                Counting.hits += 1
            return v

    triton_launch._CACHE = Counting()
    dev = torch.device("cuda", 0)
    dt = torch.bfloat16

    def sha(*ts):
        h = hashlib.sha256()
        for t in ts:
            h.update(t.detach().float().cpu().numpy().tobytes())
        return h.hexdigest()[:16]

    # Bytes: fixed inputs, forward and backward.
    g = torch.Generator().manual_seed(0)
    digests = {}
    for kind, width, gemma in (("rms", 128, False), ("rms", 1024, False), ("rms", 4096, True), ("ln", 1000, False), ("ln", 4096, False)):
        x = torch.randn(4, 64, width, generator = g).to(dev, dt).requires_grad_()
        w = torch.randn(width, generator = g).to(dev, dt).requires_grad_()
        b = torch.randn(width, generator = g).to(dev, dt).requires_grad_()
        dy = torch.randn(4, 64, width, generator = g).to(dev, dt)
        for rep in range(3):  # second and third calls take the cached path
            x.grad = w.grad = b.grad = None
            if kind == "rms":
                y = rms_layernorm.Fast_RMS_Layernorm.apply(x, w, 1e-6, gemma)
                y.backward(dy)
                d = sha(y, x.grad, w.grad if w.grad is not None else torch.zeros(1))
            else:
                y = layernorm.Fast_Layernorm.apply(x, w, b, 1e-5)
                y.backward(dy)
                d = sha(y, x.grad)
            digests.setdefault(f"{kind}{width}{'g' if gemma else ''}", []).append(d)
    res["digests"] = {k: v[0] for k, v in digests.items()}
    res["digests_stable"] = all(len(set(v)) == 1 for v in digests.values())

    # Per-call wall time, small (launch-bound) shapes.
    def bench(fn, n, reps = 7):
        for _ in range(30):
            fn()
        torch.cuda.synchronize()
        per = []
        for _ in range(reps):
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
            per.append((time.perf_counter() - t0) / n * 1e6)
        return {"median_us": statistics.median(per), "runs_us": [round(p, 3) for p in per]}

    width = 1024
    xs = torch.randn(1, 16, width, device = dev, dtype = dt)
    ws = torch.randn(width, device = dev, dtype = dt)
    bs = torch.randn(width, device = dev, dtype = dt)
    xg = xs.clone().requires_grad_()
    wg = ws.clone().requires_grad_()
    dys = torch.randn_like(xs)
    timing = {}
    with torch.no_grad():
        timing["rms_fwd"] = bench(lambda: rms_layernorm.Fast_RMS_Layernorm.apply(xs, ws, 1e-6, False), 2000)
        timing["ln_fwd"] = bench(lambda: layernorm.Fast_Layernorm.apply(xs, ws, bs, 1e-5), 2000)

    def fb():
        y = rms_layernorm.Fast_RMS_Layernorm.apply(xg, wg, 1e-6, False)
        y.backward(dys)
        xg.grad = wg.grad = None

    timing["rms_fwd_bwd"] = bench(fb, 500)
    res["timing"] = timing
    res["cache_entries"] = len(triton_launch._CACHE)
    res["cache_hits"] = Counting.hits
except Exception as e:  # noqa: BLE001
    import traceback
    res["error"] = f"{type(e).__name__}: {e}"
    res["traceback"] = traceback.format_exc()[-3000:]
open(out_path, "w", encoding = "utf-8").write(json.dumps(res, indent = 2))
