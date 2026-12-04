#!/usr/bin/env python3
"""Criteria for probes/w8win_probe.py: Studio's int8 linears at FLUX.3 Klein shapes on Windows ROCm, without and with
Triton. A measurement of the head tree only: the gates prove both phases ran on the GPU and the table carries the
numbers; the verdict is NO_REGRESSION once the gates pass."""

from __future__ import annotations

TITLE = "gfx1151 Windows: Studio int8 linears (weight-only, eager _int_mm W8A8, RDNA Triton W8A8) vs bf16"
MODE = "regression"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "windows", "nvidia", "multi_gpu"]


def _ph(head: dict, name: str) -> dict:
    return (head.get("phases") or {}).get(name) or {}


def gates(obs: dict) -> list:
    head = obs.get("head") or {}
    nt, tr = _ph(head, "notriton"), _ph(head, "triton")
    rows = [r for r in nt.get("rows") or [] if r.get("kind") == "gemm" and r.get("ms")]
    return [("notriton phase ran", nt.get("verdict") == "ok", str(nt.get("error") or nt.get("verdict"))[:200]),
            ("notriton gemm rows", len(rows) >= 4, str(len(rows))),
            ("triton phase ran", tr.get("verdict") == "ok", str(tr.get("error") or tr.get("verdict"))[:200])]


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only (head tree)"


def table(obs: dict) -> str:
    head = obs.get("head") or {}
    L = []
    for name in ("notriton", "triton"):
        ph = _ph(head, name)
        L += [f"### {name}: torch {ph.get('torch')} hip {ph.get('hip')} triton {ph.get('triton')} arch {ph.get('arch')} "
              f"tunableop {ph.get('tunableop_enabled')} rdna {ph.get('rdna_prepare')}", "",
              "| rows x K x N | bf16 ms | weight-only ms | w8a8 ms | lean ms | int_mm exact | lean == w8a8 | "
              "w8a8 maxrel vs dequant ref | relL2 w8a8 / wo / bf16 |", "|---|---|---|---|---|---|---|---|---|"]
        for r in ph.get("rows") or []:
            if r.get("kind") != "gemm":
                continue
            ms = r.get("ms") or {}
            e = r.get("rel_l2_vs_bf16_weight") or {}
            L.append(f"| {r['m']} x {r['k']} x {r['n']} | {ms.get('bf16')} | {ms.get('wo')} | {ms.get('w8a8')} | "
                     f"{ms.get('lean')} | {r.get('int_mm_exact')} | {r.get('lean_bitwise_equal_w8a8')} | "
                     f"{r.get('w8a8_vs_dequant_ref_maxrel')} | {e.get('w8a8')} / {e.get('wo')} / {e.get('bf16')} |")
            if r.get("error"):
                L.append(f"| error | {r['error'][:200]} |")
        for r in ph.get("rows") or []:
            if r.get("kind") == "sdpa":
                L += ["", f"SDPA {r.get('shape')}: {r.get('ms')} errors {r.get('errors')}"]
            if r.get("parts_ms"):
                L += [f"- parts {r['m']}x{r['k']}x{r['n']}: {r['parts_ms']}"]
        L.append("")
    return "\n".join(L)
