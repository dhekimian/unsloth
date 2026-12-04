#!/usr/bin/env python3
"""Probe: Studio's int8 linears at FLUX.3 Klein 1024^2 shapes on Windows ROCm, without and with Triton (observes only;
judged by criteria/w8win.py).

Head state only. Phase "notriton": the job venv as a pip-installed ROCm torch leaves it (no Triton; ``triton`` is
also blocked in sys.modules). Phase "triton": after ``pip install triton-windows>=3.8,<3.9`` (Studio's setup.ps1
spec for a ROCm torch 2.11 / 2.12). Each phase is a fresh process.

Per (rows, K, N), arms timed interleaved with CUDA events (median of --rounds):
  bf16      F.linear with the bf16 weight (Studio's shipped TunableOp table for this build loaded, as Studio does)
  wo        Studio NativeWeightOnlyLinear int8 weight-only (dequant + bf16 GEMM): today's Windows explicit int8
  w8a8      Studio NativeWeightOnlyLinear int8 act_int8 + ConvRot 256 (eager: torch._int_mm; Triton: RDNA kernels)
  lean      notriton only: the same eager W8A8 maths with one fewer pass on each side (no clamp, epilogue written
            straight to bf16); must be bit-identical to w8a8
Checks: torch._int_mm vs a float64 product of the same codes (exact int32), w8a8 / lean vs a float64 dequant
reference of the same codes, lean == w8a8 bitwise, w8a8 / wo vs the bf16 weight (relative L2 error).
Also SDPA at Klein's joint length (default dispatch and each forced backend).

  python w8win_probe.py --state head --checkout <tree> --out obs.json [--rounds 20]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

GEMM_SHAPES = [(4176, 3072, 3072), (4176, 3072, 9216), (4176, 3072, 18432), (4176, 9216, 3072),
               (4096, 3072, 18432), (512, 3072, 3072)]
TRITON_SPEC = "triton-windows>=3.8,<3.9"


def _write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent = 1, default = str), encoding = "utf-8")


def phase(checkout: str, out: Path, rounds: int, name: str) -> None:
    obs: dict = {"phase": name, "rows": []}
    backend = Path(checkout).resolve() / "studio" / "backend"
    tables = sorted((backend / "core" / "inference" / "rocm_gemm_tables").glob("*hip714*.csv"))
    tables = [t for t in tables if "_train" not in t.name] or tables
    if tables:
        os.environ.update({"PYTORCH_TUNABLEOP_ENABLED": "1", "PYTORCH_TUNABLEOP_TUNING": "0",
                           "PYTORCH_TUNABLEOP_FILENAME": str(tables[0])})
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    obs["gemm_table"] = str(tables[0]) if tables else None
    sys.path.insert(0, str(backend))
    try:
        import importlib.util

        import torch
        import torch.nn.functional as F

        obs["torch"] = torch.__version__
        obs["hip"] = torch.version.hip
        obs["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
        obs["triton_spec"] = importlib.util.find_spec("triton") is not None
        try:
            import triton
            obs["triton"] = triton.__version__
        except Exception as exc:  # noqa: BLE001
            obs["triton"] = f"unavailable: {exc!r}"[:200]
        try:
            obs["tunableop_enabled"] = bool(torch.cuda.tunable.is_enabled())
        except Exception as exc:  # noqa: BLE001
            obs["tunableop_enabled"] = repr(exc)[:100]
        from core.inference import diffusion_native_quant as NQ
        from core.inference import diffusion_native_w8a8_rdna as R

        C = NQ.native_linear_class()
        dev = torch.device("cuda", 0)
        try:
            obs["rdna_prepare"] = R.prepare(dev)
            obs["rdna_state"] = R.state() if hasattr(R, "state") else None
        except Exception as exc:  # noqa: BLE001
            obs["rdna_prepare"] = repr(exc)[:300]

        def timeit(fns: dict) -> dict:
            for fn in fns.values():
                for _ in range(3):
                    fn()
            torch.cuda.synchronize()
            ts = {k: [] for k in fns}
            names = list(fns)
            for r in range(rounds):
                for n in names[r % len(names):] + names[: r % len(names)]:
                    e0, e1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                    e0.record()
                    fns[n]()
                    e1.record()
                    e1.synchronize()
                    ts[n].append(e0.elapsed_time(e1))
            return {k: round(sorted(v)[len(v) // 2], 4) for k, v in ts.items()}

        def lean(layer, x):
            """Eager W8A8 with the clamp dropped (|x * recip| < 127.5 by construction) and the epilogue stored as bf16
            from the same fp32 maths: bit-identical to _int_mm_rows + .to(x.dtype)."""
            x2 = x.reshape(-1, layer.in_features)
            if layer.rot_group:
                g = layer.rot_group
                x2 = (x2.reshape(x2.shape[0], -1, g) @ layer.rot_h.to(x2.dtype)).reshape(x2.shape)
            xs = torch.linalg.vector_norm(x2, ord = float("inf"), dim = 1, keepdim = True, dtype = torch.float32)
            xs = xs.clamp_(min = 1e-12).div_(127.0)
            xq = torch.mul(x2, xs.reciprocal()).round_().to(torch.int8)
            acc = torch._int_mm(xq, layer.weight_q.t())
            tmp = torch.mul(acc, xs)
            out = torch.empty(tmp.shape, dtype = x.dtype, device = x.device)
            ws = layer.weight_scale.view(torch.float32)
            if layer.bias is not None:
                torch.addcmul(layer.bias.float(), tmp, ws, out = out)
            else:
                torch.mul(tmp, ws, out = out)
            return out

        gen = torch.Generator(device = "cpu").manual_seed(0)
        with torch.inference_mode():
            for m, k, n in GEMM_SHAPES:
                row: dict = {"kind": "gemm", "m": m, "k": k, "n": n}
                try:
                    x = (torch.randn(m, k, generator = gen) * 2).to(torch.bfloat16).to(dev)
                    lin = torch.nn.Linear(k, n, bias = False, dtype = torch.bfloat16)
                    lin.weight.data.copy_((torch.randn(n, k, generator = gen) * 0.02).to(torch.bfloat16))
                    lin = lin.to(dev)
                    wo = C(lin, "int8", act_int8 = False)
                    wa = C(lin, "int8", act_int8 = True, rot_group = 256)
                    row["w8a8_route"] = {"rdna": bool(getattr(wa, "_rdna", False)),
                                         "rdna_rocm": bool(getattr(wa, "_rdna_rocm", False))}
                    fns = {"bf16": lambda: F.linear(x, lin.weight), "wo": lambda: wo(x), "w8a8": lambda: wa(x)}
                    if name == "notriton":
                        fns["lean"] = lambda: lean(wa, x)
                    row["ms"] = timeit(fns)
                    # exactness and accuracy
                    ref = (x.double() @ lin.weight.double().t())
                    refn = ref.norm()
                    o_wa = wa(x)
                    o_wo = wo(x)
                    row["rel_l2_vs_bf16_weight"] = {"w8a8": float((o_wa.double() - ref).norm() / refn),
                                                    "wo": float((o_wo.double() - ref).norm() / refn),
                                                    "bf16": float((F.linear(x, lin.weight).double() - ref).norm() / refn)}
                    # the codes the eager path quantises, rebuilt here
                    g = 256
                    xr = (x.reshape(m, -1, g) @ wa.rot_h.to(x.dtype)).reshape(m, k)
                    xs = torch.linalg.vector_norm(xr, ord = float("inf"), dim = 1, keepdim = True,
                                                  dtype = torch.float32).clamp_(min = 1e-12).div_(127.0)
                    xq = torch.mul(xr, xs.reciprocal()).round_().clamp_(-127, 127).to(torch.int8)
                    try:
                        acc = torch._int_mm(xq, wa.weight_q.t())
                        exact = xq.double() @ wa.weight_q.double().t()
                        row["int_mm_exact"] = bool(torch.equal(acc.double(), exact))
                        deq = exact * xs.double() * wa.weight_scale.view(torch.float32).double()
                        dn = deq.abs().max()
                        row["w8a8_vs_dequant_ref_maxrel"] = float((o_wa.double() - deq).abs().max() / dn)
                        if name == "notriton":
                            o_ln = lean(wa, x)
                            row["lean_bitwise_equal_w8a8"] = bool(torch.equal(o_ln, o_wa))
                            row["lean_vs_dequant_ref_maxrel"] = float((o_ln.double() - deq).abs().max() / dn)
                        del acc, exact, deq
                    except Exception as exc:  # noqa: BLE001
                        row["int_mm_error"] = repr(exc)[:300]
                    row["tflops"] = {kk: round(2 * m * n * k / (v * 1e-3) / 1e12, 2) for kk, v in row["ms"].items()}
                    # eager W8A8 pieces (notriton): where the time goes
                    if name == "notriton":
                        acc = torch._int_mm(xq, wa.weight_q.t())
                        ws = wa.weight_scale.view(torch.float32)
                        parts = {
                            "rotate": lambda: (x.reshape(m, -1, g) @ wa.rot_h.to(x.dtype)).reshape(m, k),
                            "quant_stock": lambda: torch.mul(xr, xs.reciprocal()).round_().clamp_(-127, 127).to(
                                torch.int8),
                            "amax": lambda: torch.linalg.vector_norm(xr, ord = float("inf"), dim = 1, keepdim = True,
                                                                     dtype = torch.float32),
                            "int_mm": lambda: torch._int_mm(xq, wa.weight_q.t()),
                            "epi_stock": lambda: torch.mul(acc, xs).mul_(ws).to(torch.bfloat16),
                            "dequant_wo": lambda: wo._forward_weight(x),
                        }
                        row["parts_ms"] = timeit(parts)
                        del acc
                except Exception as exc:  # noqa: BLE001
                    row["error"] = repr(exc)[:500]
                    row["traceback"] = traceback.format_exc()[-2000:]
                obs["rows"].append(row)
                print("GEMM", name, m, k, n, row.get("ms"), row.get("int_mm_exact"), flush = True)
                _write(out, obs)
                torch.cuda.empty_cache()
            if name == "notriton":
                from torch.nn.attention import SDPBackend, sdpa_kernel
                q, kk_, v = (torch.randn(1, 24, 4176, 128, generator = gen).to(torch.bfloat16).to(dev)
                             for _ in range(3))
                arms = {"default": None, "flash": SDPBackend.FLASH_ATTENTION,
                        "efficient": SDPBackend.EFFICIENT_ATTENTION, "math": SDPBackend.MATH}
                srow: dict = {"kind": "sdpa", "shape": [1, 24, 4176, 128], "ms": {}, "errors": {}}
                for an, be in arms.items():
                    def call(be = be):
                        if be is None:
                            return F.scaled_dot_product_attention(q, kk_, v)
                        with sdpa_kernel([be]):
                            return F.scaled_dot_product_attention(q, kk_, v)
                    try:
                        srow["ms"].update(timeit({an: call}))
                    except Exception as exc:  # noqa: BLE001
                        srow["errors"][an] = repr(exc)[:200]
                obs["rows"].append(srow)
                print("SDPA", srow, flush = True)
        obs["verdict"] = "ok"
    except Exception as exc:  # noqa: BLE001
        obs["verdict"] = "error"
        obs["error"] = repr(exc)[:1000]
        obs["traceback"] = traceback.format_exc()[-4000:]
    _write(out, obs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--rounds", type = int, default = 20)
    ap.add_argument("--phase", default = None)
    a = ap.parse_args()
    out = Path(a.out)
    if a.phase:
        if a.phase == "notriton":
            sys.modules["triton"] = None  # type: ignore[assignment]
        phase(a.checkout, out, a.rounds, a.phase)
        return 0
    obs: dict = {"state": a.state, "phases": {}}
    if a.state != "head":
        obs["skipped"] = "measured on the head tree only"
        _write(out, obs)
        return 0
    me = str(Path(__file__).resolve())
    for name in ("notriton", "triton"):
        if name == "triton":
            r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
                                TRITON_SPEC], capture_output = True, text = True, encoding = "utf-8",
                               errors = "replace", timeout = 1200)
            obs["triton_install"] = {"rc": r.returncode, "tail": (r.stdout + r.stderr)[-1500:]}
        po = out.with_name(out.stem + f"_{name}.json")
        try:
            r = subprocess.run([sys.executable, "-u", me, "--state", a.state, "--checkout", a.checkout,
                                "--out", str(po), "--rounds", str(a.rounds), "--phase", name],
                               capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                               timeout = 2400)
            obs.setdefault("logs", {})[name] = {"rc": r.returncode, "tail": (r.stdout + r.stderr)[-3000:]}
            print(r.stdout[-3000:], r.stderr[-3000:], flush = True)
        except Exception as exc:  # noqa: BLE001
            obs.setdefault("logs", {})[name] = {"error": repr(exc)[:300]}
        try:
            obs["phases"][name] = json.loads(po.read_text(encoding = "utf-8"))
        except Exception as exc:  # noqa: BLE001
            obs["phases"][name] = {"verdict": "missing", "error": repr(exc)[:200]}
        _write(out, obs)
    obs["verdict"] = "ok" if all(p.get("verdict") == "ok" for p in obs["phases"].values()) else "partial"
    _write(out, obs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
