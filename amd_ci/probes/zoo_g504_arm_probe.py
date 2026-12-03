# One arm per process (argv: arm root, mode, out prefix). Modes: dump (finite-input JSD outputs for the bitwise A/B,
# kernel variants / spills), neginf (masked-bias JSD vs fp64, NaN counts), compile (fullgraph breaks + drift), time.
import json, math, os, sys, time, types

ARM_ROOT, MODE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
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
assert fl._use_triton(dev), "Triton JSD path unavailable"

# Inductor route without the unsloth_zoo.temporary_patches import chain: compile the arm's own _jsd_body.
_COMPILED = {}
def _compiled_body(device):
    if "fn" not in _COMPILED:
        _COMPILED["fn"] = torch.compile(fl._jsd_body, dynamic = False, fullgraph = True)
    return _COMPILED["fn"]


def route(path):
    fl._TRITON_BROKEN.clear()
    if path == "triton":
        fl._use_triton = ORIG_USE
        fl._jsd_compiled = ORIG_COMP
    else:
        fl._use_triton = lambda device: False
        fl._jsd_compiled = _compiled_body if path == "inductor" else (lambda device: None)


ORIG_USE, ORIG_COMP = fl._use_triton, fl._jsd_compiled
TRITON_CALLS = [0]
_REAL_TRITON = fl._jsd_triton
def _counted_triton(*a, **k):
    TRITON_CALLS[0] += 1
    return _REAL_TRITON(*a, **k)
fl._jsd_triton = _counted_triton


def kernels():
    return {k: getattr(fl, k) for k in dir(fl) if k.startswith("_fl_jsd") and hasattr(getattr(fl, k), "device_caches")}


def variant_census():
    out = {}
    for name, k in kernels().items():
        n, spills = 0, []
        for d, cache in k.device_caches.items():
            for ck in cache[0].values():
                n += 1
                try:
                    if hasattr(ck, "_init_handles"):
                        ck._init_handles()
                    spills.append(int(getattr(ck, "n_spills", -1)))
                except Exception:
                    spills.append(-2)
        if n:
            out[name] = {"variants": n, "spills": spills}
    return out


def make(dtype, N, H, HT, V, seed, train_head, with_bias, peaked = False):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(N, H, generator = g)
    w = torch.randn(V, H, generator = g) * H**-0.5 * 2
    ht = torch.randn(N, HT, generator = g)
    wt = torch.randn(V, HT, generator = g) * HT**-0.5 * 2
    sb = torch.randn(V, generator = g) * 0.1
    tb = torch.randn(V, generator = g) * 0.1
    if peaked:
        sb[3] += 30.0
        tb[3] += 25.0
    h = h.to(dev, dtype).requires_grad_(True)
    w = w.to(dev, dtype).requires_grad_(train_head)
    sb = sb.to(dev, dtype).requires_grad_(train_head) if with_bias else None
    tb = tb.to(dev, dtype) if with_bias else None
    return h, w, ht.to(dev, dtype), wt.to(dev, dtype), sb, tb


def jsd(h, w, ht, wt, sb, tb, **kw):
    return fl.fused_linear_jsd(h, w, ht, wt, student_bias = sb, teacher_bias = tb, **kw)


if MODE == "dump":
    res = {}
    i = 0
    for path in ("triton", "inductor"):
        route(path)
        for dtype in [torch.float32] + HALF:
            for (N, H, HT, V) in [(37, 64, 48, 4103), (37, 64, 48, 8229), (64, 128, 96, 151936)]:
                for beta in (0.0, 0.1, 0.5, 0.995, 1.0):
                    for T, scap, tcap in [(1.0, 0.0, 0.0), (0.7, 30.0, 20.0)]:
                        for train_head, with_bias, peaked in [(False, False, False), (True, True, True)]:
                            if path == "inductor" and (V == 151936 or dtype != torch.float32):
                                continue  # the Inductor body is the fp32-stat fallback: keep the job short
                            i += 1
                            h, w, ht, wt, sb, tb = make(dtype, N, H, HT, V, i, train_head, with_bias, peaked)
                            mask = torch.ones(N, dtype = torch.bool, device = dev)
                            mask[::5] = False
                            loss = jsd(h, w, ht, wt, sb, tb, mask = mask, beta = beta, temperature = T,
                                       student_logit_softcapping = scap, teacher_logit_softcapping = tcap,
                                       student_logit_scale = 1.0 if scap == 0 else 1.1)
                            loss.backward()
                            tag = f"{path}_{dtype}_{V}_{beta}_{T}_{train_head}"
                            res[tag + "_loss"] = [loss.detach().cpu()]
                            res[tag + "_grad"] = [x.grad.detach().cpu() for x in (h, w, sb) if x is not None and x.grad is not None]
                            with torch.no_grad():
                                res[tag + "_nograd"] = [jsd(h, w, ht, wt, sb, tb, beta = beta, temperature = T).cpu()]
        # Raw-logit Triton body on peaked / plain rows (dz too), odd vocab.
    route("triton")
    g = torch.Generator().manual_seed(4)
    for Vb in (10007, 151936):
        s = torch.randn(9, Vb, generator = g) * 3
        t = torch.randn(9, Vb, generator = g) * 3
        s[0, 5] += 60.0; t[1, 9] += 40.0; s[2, 7] += 30.0; t[2, 7] += 30.0
        for beta in (0.0, 0.3, 0.995, 1.0):
            for tf in [(1.0, 0.0, 1.0, 0.0), (1.3, 4.0, 0.8, 3.0)]:
                row, dz = fl._jsd_triton(s.cuda(), t.cuda(), torch.tensor(0.37).cuda(), beta, 1 / 0.9, *tf, True, torch.float32)
                res[f"raw_{Vb}_{beta}_{tf}"] = [row.cpu(), dz.cpu()]
    torch.save(res, OUT + ".pt")
    json.dump({"census": variant_census(), "broken": [str(d) for d in fl._TRITON_BROKEN], "calls": dict(fl.CALLS)},
              open(OUT + ".json", "w"), indent = 1)
    print("dump", len(res), flush = True)

elif MODE == "neginf":
    rep = {"cells": []}
    BLOCK = fl._JSD_BLOCK
    for path in ("triton", "inductor", "eager"):
        route(path)
        for dtype in [torch.float32] + HALF:
            for case in ("both", "teacher", "student"):
                for beta in (0.0, 0.1, 0.5, 0.995, 1.0):
                    for train_head in (False, True):
                        if path != "triton" and dtype != torch.float32:
                            continue
                        N, H, HT, V = 24, 64, 48, 3 * BLOCK + 37
                        h, w, ht, wt, sb, tb = make(dtype, N, H, HT, V, 7, train_head, True, peaked = dtype == torch.float32)
                        msk = torch.zeros(V, dtype = torch.bool)
                        msk[BLOCK:2 * BLOCK] = True
                        msk[torch.arange(11, V, 97)] = True
                        msk[-3:] = True
                        msk = msk.to(dev)
                        with torch.no_grad():
                            if case in ("both", "student"):
                                sb[msk] = NEG
                            if case in ("both", "teacher"):
                                tb[msk] = NEG
                            if case == "teacher":
                                tb[3] = NEG
                        before = TRITON_CALLS[0]
                        loss = jsd(h, w, ht, wt, sb, tb, beta = beta, temperature = 0.9)
                        loss.backward()
                        # fp64 oracle: -inf as -1e4 (probability exactly 0 in fp64, so 0 log 0 = 0).
                        hd = h.detach().double().requires_grad_(True)
                        wd = w.detach().double().requires_grad_(train_head)
                        sbd = torch.where(torch.isneginf(sb.detach().double()), -1e4, sb.detach().double())
                        tbd = torch.where(torch.isneginf(tb.double()), -1e4, tb.double())
                        zs = (hd @ wd.t() + sbd) / 0.9
                        zt = (ht.double() @ wt.double().t() + tbd) / 0.9
                        ls, lt = torch.log_softmax(zs, -1), torch.log_softmax(zt, -1)
                        if beta == 0.0:
                            rows = (lt.exp() * (lt - ls)).sum(-1)
                        elif beta == 1.0:
                            rows = (ls.exp() * (ls - lt)).sum(-1)
                        else:
                            mm = torch.logsumexp(torch.stack([ls + math.log(1 - beta), lt + math.log(beta)]), 0)
                            rows = beta * (lt.exp() * (lt - mm)).sum(-1) + (1 - beta) * (ls.exp() * (ls - mm)).sum(-1)
                        ref = rows.mean()
                        ref.backward()
                        infinite = (case, beta) in {("teacher", 1.0), ("student", 0.0)}
                        cell = dict(path = path, dtype = str(dtype), case = case, beta = beta, train_head = train_head,
                                    infinite = infinite, loss = float(loss), ref = float(ref),
                                    loss_nan = bool(torch.isnan(loss)),
                                    hgrad_nan = int(torch.isnan(h.grad).sum()),
                                    wgrad_nan = int(torch.isnan(w.grad).sum()) if train_head else 0,
                                    bgrad_nan = int(torch.isnan(sb.grad).sum()) if train_head else 0)
                        if not infinite:
                            cell["loss_rel"] = abs(float(loss) - float(ref)) / max(abs(float(ref)), 1e-12)
                            gh, gr = h.grad.double().cpu(), hd.grad.cpu()
                            # Against the oracle rounded to the grad dtype (half grads of tiny losses underflow alike).
                            gr_r = gr.to(h.dtype).double()
                            cell["hgrad_abserr"] = float((gh - gr_r).abs().max())
                            cell["hgrad_scale"] = float(gr.abs().max())
                            cell["hgrad_rel"] = cell["hgrad_abserr"] / max(cell["hgrad_scale"], 1e-30)
                            if train_head:
                                cell["masked_w_rows_grad_max"] = float(w.grad[torch.isneginf(sb)].abs().max()) if case != "teacher" else None
                                cell["masked_b_grad_max"] = float(sb.grad[torch.isneginf(sb)].abs().max()) if case != "teacher" else None
                        cell["triton_calls"] = TRITON_CALLS[0] - before
                        cell["broken"] = [str(d) for d in fl._TRITON_BROKEN]
                        rep["cells"].append(cell)
    rep["_device"] = {"name": torch.cuda.get_device_name(), "hip": torch.version.hip,
                      "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)}
    json.dump(rep, open(OUT + ".json", "w"), indent = 1)
    bad = [c for c in rep["cells"] if c["loss_nan"] or c["hgrad_nan"] or c["wgrad_nan"] or c["bgrad_nan"]]
    print("neginf cells", len(rep["cells"]), "with NaN", len(bad), flush = True)

elif MODE == "compile":
    import torch._dynamo as dynamo
    from torch._dynamo.utils import counters
    route("triton")
    rep = {}
    for beta in (0.0, 0.5, 1.0):
        for masked in (False, True):
            dynamo.reset(); counters.clear()
            h, w, ht, wt, sb, tb = make(torch.float32, 32, 64, 48, 8229, 3, False, True)
            if masked:
                with torch.no_grad():
                    sb[4096:8192] = NEG; tb[4096:8192] = NEG
            f = lambda h: jsd(h, w, ht, wt, sb, tb, beta = beta)  # noqa: E731
            le = f(h); le.backward(); ge = h.grad.clone(); h.grad = None
            fc = torch.compile(f, fullgraph = True)
            lc = fc(h); lc.backward(); gc = h.grad.clone(); h.grad = None
            rep[f"{beta}_{masked}"] = dict(breaks = sum(counters["graph_break"].values()),
                                          equal = bool(torch.equal(le, lc) and torch.equal(ge, gc)),
                                          finite = bool(torch.isfinite(lc) and torch.isfinite(gc).all()))
    json.dump(rep, open(OUT + ".json", "w"), indent = 1)
    print("compile", rep, flush = True)

elif MODE == "time":
    route("triton")
    dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
    h, w, ht, wt, sb, tb = make(dtype, 4096, 1024, 1024, 151936, 0, False, False)
    def step():
        h.grad = None
        jsd(h, w, ht, wt, None, None, beta = 0.5).backward()
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    ts = []
    for _ in range(10):
        t0 = time.perf_counter(); step(); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    free = torch.cuda.mem_get_info()[0] // 2**20
    r = {"median_ms": ts[len(ts) // 2], "min_ms": ts[0], "free_mib": free}
    json.dump(r, open(OUT + ".json", "w"))
    print(r, flush = True)
