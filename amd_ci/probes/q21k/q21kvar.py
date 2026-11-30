#!/usr/bin/env python3
"""Probe-only HIP variants of the merged Qwen-Image-2.1 q/k RMSNorm + RoPE + K/V pack kernel.

The merged kernel factory (``diffusion_qwenimage21_qkrope._kernel``) is read from the checkout's own source and
rewritten by text substitution into a module file under a work dir (Triton needs real source files), so every
variant is the merged kernel except the named constructs:

  acc   fma        ``acc + v * v`` (Triton's default fp fusion contracts it to an fma, as on NVIDIA)
        rn_asm     ``acc + rn(v * v)``, rn = AMDGPU ``v_mul_f32`` inline asm (cannot be contracted)
        rn_nofuse  ``acc + v * v`` launched with ``enable_fp_fusion=False``
  red   sum        stock: lane l sums 4l..4l+3, ``tl.sum`` over 32 lanes
        down       lane-of-4 sums, explicit halving tree (lane i + lane i+16, ...: WARP_SHFL_DOWN 16..1)
        up         lane-of-4 sums, explicit adjacent tree (lane i + lane i+1, ...: Reduce.cuh offsets 1..16)
        down64     lane l sums 2l, 2l+1 over 64 lanes, halving tree (wave64 shape)
        seq        one sequential sum over the 128 columns
  norm  fused      stock ``w * (rstd * x)`` with one rounding
        comp       composite ATen order: ``round(rstd * x)`` then ``round(w * that)``
  rsq   lib        ``libdevice.rsqrt``; ``sqrt`` = ``1 / sqrt_rn``; ``math`` = ``tl.math.rsqrt``
  rope  fma        stock orientations (EVEN_X / ODD_X); ``n`` = unfused ``rn(a c) - rn(b d)`` (asm muls)

The PTX ``mul.rn`` inline asm and ``libdevice.div_rn`` / ``add_rn`` are CUDA-only; every variant replaces them with
``a * b`` / ``a / b`` / ``a + b`` (dividing by 128 is exact, so the fma or the rounding of ``sum / 128 + eps`` gives
the same value either way). ``stock`` = the merged source untouched.
Every kernel takes an extra ``NORM_ONLY`` constexpr (output = the normed rows, no RoPE) for isolating the norm.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

BEGIN = "@lru_cache(maxsize = None)\n@publishes_closure_globals\ndef _kernel() -> Any:\n"
END = "    return _q21_qk_norm_rope_pack\n"

ACC_STOCK = (
    "        acc = tl.zeros([ROWS, 32], dtype = tl.float32)\n"
    "        for j in tl.static_range(4):\n"
    "            v = tl.load(vptr + j, mask = mask, other = 0.0).to(tl.float32)\n"
    "            acc = acc + v * v\n"
    "        total = tl.sum(acc, axis = 1)\n"
)
NORM_STOCK = (
    "        xn = (w[None, :] * (rstd[:, None] * x)).to(odt).to(tl.float32)\n"
    "        pn = (wp[None, :] * (rstd[:, None] * xp)).to(odt).to(tl.float32)\n"
)
NORM_COMP = (
    "        xn = (w[None, :] * (rstd[:, None] * x).to(odt).to(tl.float32)).to(odt).to(tl.float32)\n"
    "        pn = (wp[None, :] * (rstd[:, None] * xp).to(odt).to(tl.float32)).to(odt).to(tl.float32)\n"
)
LIB_STOCK = (
    "    _rsqrt = libdevice.rsqrt\n"
    "    _div = libdevice.div_rn\n"
    "    _add = libdevice.add_rn\n"
)
MUL_STOCK = (
    "        return tl.inline_asm_elementwise(\n"
    "            \"mul.rn.f32 $0, $1, $2;\", \"=f,f,f\", [a, b], dtype = tl.float32, is_pure = True, pack = 1\n"
    "        )\n"
)
MUL_AMD = (
    "        return tl.inline_asm_elementwise(\n"
    "            \"v_mul_f32 $0, $1, $2\", \"=v,v,v\", [a, b], dtype = tl.float32, is_pure = True, pack = 1\n"
    "        )\n"
)
ROPE_STOCK = (
    "        fx = tl.fma(xn, q1, _mul_rn(p2, q2))\n"
    "        fs = tl.fma(p2, q2, _mul_rn(xn, q1))\n"
)
ROPE_N = (
    "        fx = _mul_rn(xn, q1) + _mul_rn(p2, q2)\n"
    "        fs = fx\n"
)
SIG_STOCK = "        ODD_X: tl.constexpr,\n    ):\n"
SIG_NEW = "        ODD_X: tl.constexpr,\n        NORM_ONLY: tl.constexpr = False,\n    ):\n"
Y_STOCK = "            y = _rope(xn, pn, fc, fp, even, EVEN_X, ODD_X)\n"
Y_NEW = (
    "            if NORM_ONLY:\n"
    "                y = xn\n"
    "            else:\n"
    "                y = _rope(xn, pn, fc, fp, even, EVEN_X, ODD_X)\n"
)


def _tree(kind: str, lanes: int) -> str:
    lines = []
    n = lanes
    while n > 2:
        h = n // 2
        shape = f"[ROWS, 2, {h}]" if kind == "down" else f"[ROWS, {h}, 2]"
        axis = 1 if kind == "down" else 2
        lines.append(f"        acc = tl.sum(tl.reshape(acc, {shape}), axis = {axis})\n")
        n = h
    lines.append("        total = tl.sum(acc, axis = 1)\n")
    return "".join(lines)


def _acc_block(acc: str, red: str) -> str:
    term = "_mul_rn(v, v)" if acc == "rn_asm" else "v * v"
    if red == "seq":
        return (
            "        total = tl.zeros([ROWS], dtype = tl.float32)\n"
            "        for j in tl.static_range(128):\n"
            "            v = tl.load(x_ptr + base + j, mask = row_ok, other = 0.0).to(tl.float32)\n"
            f"            total = total + {term}\n"
        )
    lanes, per = (64, 2) if red == "down64" else (32, 4)
    head = (
        f"        lane = tl.arange(0, {lanes})\n"
        f"        vptr = x_ptr + base[:, None] + {per} * lane[None, :]\n"
        f"        acc = tl.zeros([ROWS, {lanes}], dtype = tl.float32)\n"
        f"        for j in tl.static_range({per}):\n"
        "            v = tl.load(vptr + j, mask = mask, other = 0.0).to(tl.float32)\n"
        f"            acc = acc + {term}\n"
    )
    if red == "sum":
        return head + "        total = tl.sum(acc, axis = 1)\n"
    return head + _tree("down" if red in ("down", "down64") else "up", lanes)


def kernel_source(module_src: str, spec: dict) -> str:
    i = module_src.index(BEGIN)
    j = module_src.index(END, i) + len(END)
    body = module_src[i + len(BEGIN.split("\n")[0]) + 1:j]  # drop the lru_cache line, keep the rest
    body = body.replace(SIG_STOCK, SIG_NEW, 1)
    assert body.count(Y_STOCK) == 2, "kernel source moved"
    body = body.replace(Y_STOCK, Y_NEW)
    if not spec.get("stock"):
        lane_block = (
            "        lane = tl.arange(0, 32)\n"
            "        vptr = x_ptr + base[:, None] + 4 * lane[None, :]\n"
        )
        assert LIB_STOCK in body and MUL_STOCK in body and ACC_STOCK in body and NORM_STOCK in body
        assert ROPE_STOCK in body and lane_block in body
        rsq = {
            "lib": "    _rsqrt = libdevice.rsqrt\n",
            "sqrt": "    @triton.jit\n    def _rsqrt(x):\n        return 1.0 / tl.sqrt_rn(x)\n\n",
            "math": "    @triton.jit\n    def _rsqrt(x):\n        return tl.math.rsqrt(x)\n\n",
        }[spec["rsq"]]
        lib = (
            rsq
            + "    @triton.jit\n    def _div(a, b):\n        return a / b\n\n"
            + "    @triton.jit\n    def _add(a, b):\n        return a + b\n\n"
        )
        body = body.replace(LIB_STOCK, lib, 1)
        need_asm = spec["acc"] == "rn_asm" or spec.get("rope") == "n"
        body = body.replace(MUL_STOCK, MUL_AMD if need_asm else "        return a * b\n", 1)
        body = body.replace(lane_block + ACC_STOCK, _acc_block(spec["acc"], spec["red"]), 1)
        body = body.replace(NORM_STOCK, NORM_COMP if spec["norm"] == "comp" else NORM_STOCK, 1)
        if spec.get("rope") == "n":
            body = body.replace(ROPE_STOCK, ROPE_N, 1)
    head = (
        "# generated by q21kvar.py from the checkout's diffusion_qwenimage21_qkrope.py; spec "
        + json.dumps(spec, sort_keys = True) + "\n"
        "from __future__ import annotations\n"
        "from typing import Any\n"
        "import triton\n"
        "import triton.language as tl\n"
        "from core.inference.triton_closure_globals import publishes_closure_globals\n\n\n"
    )
    return head + body


def name_of(spec: dict) -> str:
    if spec.get("stock"):
        return "stock"
    return f"{spec['acc']}-{spec['red']}-{spec['norm']}-{spec['rsq']}-{spec.get('rope', 'fma')}"


class Launcher:
    """``kernel[grid](...)`` with the probe's fixed extra launch options (fp fusion, NORM_ONLY)."""

    def __init__(self, kern, fp_fusion: bool, norm_only: bool = False):
        self.kern, self.fp_fusion, self.norm_only = kern, fp_fusion, norm_only

    def __getitem__(self, grid):
        k = self.kern[grid]

        def call(*args, **kw):
            if self.norm_only:
                kw["NORM_ONLY"] = True
            if not self.fp_fusion:
                kw["enable_fp_fusion"] = False
            return k(*args, **kw)

        return call


def build(module_file: str, spec: dict, work: str):
    src = Path(module_file).read_text(encoding = "utf-8")
    text = kernel_source(src, spec)
    tag = name_of(spec) + "_" + hashlib.sha256(text.encode()).hexdigest()[:8]
    d = Path(work)
    d.mkdir(parents = True, exist_ok = True)
    p = d / f"q21kv_{tag.replace('-', '_')}.py"
    p.write_text(text, encoding = "utf-8")
    modname = p.stem
    if modname in sys.modules:
        mod = sys.modules[modname]
    else:
        s = importlib.util.spec_from_file_location(modname, p)
        mod = importlib.util.module_from_spec(s)
        sys.modules[modname] = mod
        s.loader.exec_module(mod)
    kern = mod._kernel()
    return kern, str(p)


def launcher(module_file: str, spec: dict, work: str, norm_only: bool = False) -> Launcher:
    kern, _ = build(module_file, spec, work)
    return Launcher(kern, fp_fusion = spec.get("acc") != "rn_nofuse", norm_only = norm_only)
