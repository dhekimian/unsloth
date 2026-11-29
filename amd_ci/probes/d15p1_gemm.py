#!/usr/bin/env python3
"""D15-P1 GEMM tool (gfx1151). Observes only; JSON to --out.

  tune   offline TunableOp tuning of every signature in --untuned (env: ENABLED=1, TUNING=1, FILENAME set by the
         orchestrator), one signature at a time with its wall time; results are written by torch at exit.
  bench  per signature: the default route (TunableOp off, rocBLAS preferred as unsloth_zoo sets it on RDNA) vs the
         tuned pick (TunableOp on, tuning off, --results read), CUDA-event median time, and both against an fp32
         reference of the same bf16 inputs.

Signature parsing mirrors torch.cuda.tunable._process_single_offline_gemm (torch 2.14), so the matrices reproduce
the recorded call: GemmTunableOp_<dtype>_<BA layout>,<ba>_<n>_<m>_<k>_ld_<ldb>_<lda>_<ldc>, torch.mm(A[m,k], B[k,n]).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices = ("tune", "bench"))
ap.add_argument("--untuned", required = True)
ap.add_argument("--results", default = None)
ap.add_argument("--out", required = True)
ap.add_argument("--max-sigs", type = int, default = 0)
args = ap.parse_args()
res: dict = {"cmd": args.cmd, "untuned": args.untuned, "results": args.results}


def dump():
    with open(args.out, "w", encoding = "utf-8") as fh:
        json.dump(res, fh, indent = 2, default = str)


def sig_lines(path):
    out = []
    with open(path, encoding = "utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(("Gemm", "ScaledGemm")) and line not in out:
                out.append(line)
    # bf16 / fp16 (the training GEMMs) first, so --max-sigs keeps them
    return sorted(out, key = lambda ln: 0 if ("_BFloat16_" in ln or "_Half_" in ln) else 1)


def parse(line, torch):
    head, params = line.split(",")[0], line.split(",")[1]
    op_sig, dt, layout = head.split("_")
    dtype = {"BFloat16": torch.bfloat16, "Half": torch.half, "Float": torch.float32, "float": torch.float32}[dt]
    transB, transA = layout[0] == "T", layout[1] == "T"
    p = params.split("_")
    n, m, k = (int(x) for x in p[1:4])
    b = 1
    if op_sig == "GemmStridedBatchedTunableOp":
        assert p[6] == "ld", params
        ldb, lda, ldc = (int(x) for x in p[7:10])
        b = int(p[5])
    else:
        assert p[4] == "ld", params
        ldb, lda, ldc = (int(x) for x in p[5:8])
    return dict(op = op_sig, dtype = dtype, transA = transA, transB = transB, m = m, n = n, k = k, b = b,
                lda = lda, ldb = ldb, ldc = ldc, sub = not (lda == (m if transA else k) and ldb == (k if transB else n) and ldc == n))


def make(s, torch, gen):
    m, n, k, b, dt = s["m"], s["n"], s["k"], s["b"], s["dtype"]

    def rnd(*shape):
        return (torch.randn(*shape, generator = gen, device = "cuda", dtype = torch.float32)).to(dt)

    if s["op"] == "GemmTunableOp":
        if s["sub"]:
            rows = max(s["ldc"], k)
            A, B = rnd(rows, s["lda"]), rnd(rows, s["ldb"])
            a = A[:k, :m].t() if s["transA"] else A[:m, :k]
            bb = B[:n, :k].t() if s["transB"] else B[:k, :n]
        else:
            a = rnd(k, m).t() if s["transA"] else rnd(m, k)
            bb = rnd(n, k).t() if s["transB"] else rnd(k, n)
        return a, bb, torch.mm
    if s["sub"]:
        rows = max(s["ldc"], k)
        A, B = rnd(b, rows, s["lda"]), rnd(b, rows, s["ldb"])
        a = A[:, :k, :m].transpose(1, 2) if s["transA"] else A[:, :m, :k]
        bb = B[:, :n, :k].transpose(1, 2) if s["transB"] else B[:, :k, :n]
    else:
        a = rnd(b, k, m).transpose(1, 2) if s["transA"] else rnd(b, m, k)
        bb = rnd(b, n, k).transpose(1, 2) if s["transB"] else rnd(b, k, n)
    return a, bb, torch.bmm


def time_it(fn, a, b, torch):
    for _ in range(3):
        fn(a, b)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
    e0.record()
    fn(a, b)
    e1.record()
    torch.cuda.synchronize()
    one = max(e0.elapsed_time(e1), 1e-3)
    iters = int(min(200, max(10, 60.0 / one)))
    ts = []
    for _ in range(iters):
        e0, e1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        e0.record()
        fn(a, b)
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1))
    ts.sort()
    return ts[len(ts) // 2], ts[0], ts[-1], iters


def err(c, ref):
    d = c.float() - ref
    return {"rel_l2": float(d.norm() / ref.norm().clamp_min(1e-30)), "max_abs": float(d.abs().max()),
            "ref_max_abs": float(ref.abs().max()), "finite": bool(c.isfinite().all().item())}


def write_table(tun):
    """torch's CSV layout, written atomically after every signature (torch itself writes only at a clean exit)."""
    rows = list(tun.get_results() or ())
    lines = [f"Validator,{k},{v}" for k, v in (tun.get_validators() or ())]
    lines += [",".join(str(x) for x in r) for r in rows]
    tmp = args.results + ".tmp"
    with open(tmp, "w", encoding = "utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    os.replace(tmp, args.results)
    return len(rows)


def tune(torch):
    tun = torch.cuda.tunable
    res["enabled"], res["tuning"] = tun.is_enabled(), tun.tuning_is_enabled()
    res["filename"] = tun.get_filename()
    lines = sig_lines(args.untuned)
    if args.max_sigs:
        lines = lines[: args.max_sigs]
    res["n_sigs"] = len(lines)
    res["per_sig"] = []
    dev = torch.cuda.current_device()
    single = getattr(tun, "_process_single_offline_gemm", None)
    for line in lines:
        t0 = time.time()
        rec = {"sig": line}
        try:
            if single is not None:
                single(line, dev)
            else:
                tmp = args.out + ".one.csv"
                with open(tmp, "w", encoding = "utf-8") as fh:
                    fh.write(line + "\n")
                tun.tune_gemm_in_file(tmp)
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"[:600]
        rec["tune_s"] = round(time.time() - t0, 2)
        res["per_sig"].append(rec)
        res["n_results_so_far"] = write_table(tun)
        dump()
    res["n_results"] = write_table(tun)
    res["validators"] = [list(v) for v in (tun.get_validators() or ())]


def bench(torch):
    # The default route: what unsloth_zoo sets on RDNA (rocBLAS preferred, addmm off hipBLASLt). No TunableOp env here,
    # so the Python switch alone decides (PYTORCH_TUNABLEOP_ENABLED=1 in the env would force it on).
    assert not any(k.startswith("PYTORCH_TUNABLEOP_") for k in os.environ), "bench must run without TunableOp env"
    try:
        torch.backends.cuda.preferred_blas_library("cublas")
    except Exception as e:  # noqa: BLE001
        res["pref_error"] = repr(e)
    res["preferred_blas_library"] = str(torch.backends.cuda.preferred_blas_library())
    tun = torch.cuda.tunable
    picks = {}
    with open(args.results, encoding = "utf-8") as fh:
        for line in fh:
            parts = line.strip().split(",")
            if len(parts) >= 4 and parts[0].startswith(("Gemm", "ScaledGemm")):
                picks[parts[0] + "," + parts[1]] = {"solution": parts[2], "tuned_ms": float(parts[3])}
    lines = sig_lines(args.untuned)
    if args.max_sigs:
        lines = lines[: args.max_sigs]
    gen = torch.Generator(device = "cuda").manual_seed(0)
    rows = []
    built = []
    for line in lines:
        key = ",".join(line.split(",")[:2])
        rec = {"sig": key, **picks.get(key, {"solution": None})}
        try:
            s = parse(line, torch)
            rec.update({k: s[k] for k in ("op", "m", "n", "k", "b", "transA", "transB", "sub")})
            rec["dtype"] = str(s["dtype"])
            a, b, fn = make(s, torch, gen)
            built.append((rec, a, b, fn))
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"build {type(e).__name__}: {e}"[:400]
        rows.append(rec)
    res["rows"] = rows
    tun.enable(False)
    for rec, a, b, fn in built:
        try:
            ref = fn(a.float(), b.float())
            rec["default_ms"], rec["default_min"], rec["default_max"], rec["iters"] = time_it(fn, a, b, torch)
            rec["default_err"] = err(fn(a, b), ref)
            del ref
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"default {type(e).__name__}: {e}"[:400]
    dump()
    tun.enable(True)
    tun.tuning_enable(False)
    try:
        rec_untuned = getattr(tun, "record_untuned_enable", None)
        if rec_untuned:
            rec_untuned(False)
    except Exception:  # noqa: BLE001
        pass
    res["read_file"] = tun.read_file(args.results)
    res["n_results_loaded"] = len(list(tun.get_results() or ()))
    res["validators"] = [list(v) for v in (tun.get_validators() or ())]
    for rec, a, b, fn in built:
        if "default_ms" not in rec:
            continue
        try:
            rec["tuned_ms"], rec["tuned_min"], rec["tuned_max"], _ = time_it(fn, a, b, torch)
            rec["_tuned_out"] = fn(a, b)
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"tuned {type(e).__name__}: {e}"[:400]
    tun.enable(False)
    for rec, a, b, fn in built:
        out = rec.pop("_tuned_out", None)
        if out is None:
            continue
        ref = fn(a.float(), b.float())
        rec["tuned_err"] = err(out, ref)
        rec["tuned_vs_default_rel_l2"] = float((out.float() - fn(a, b).float()).norm() / ref.norm().clamp_min(1e-30))
        rec["speedup"] = rec["default_ms"] / rec["tuned_ms"] if rec.get("tuned_ms") else None
        del ref, out


def main():
    import torch
    p = torch.cuda.get_device_properties(0)
    res["versions"] = {"torch": torch.__version__, "hip": torch.version.hip, "arch": getattr(p, "gcnArchName", None)}
    (tune if args.cmd == "tune" else bench)(torch)


try:
    main()
except Exception as e:  # noqa: BLE001
    res["error"] = f"{type(e).__name__}: {e}"
    res["traceback"] = traceback.format_exc()[-4000:]
dump()
sys.stdout.flush()
