"""Criteria: PR 19776 on Linux gfx1151 must change nothing. The new reader is Windows-only.

Regression when, at the head, any of: the reader returns non-None or reads anything, a carve-out read or
PowerShell spawn happens, a usable reading departs from the base formula min(HIP free, available) -
reserve (ramhold and reporter make the cap bind; reporter also patches the registry carve-out to 32 GiB,
which the head must ignore off Windows), or a test that passes at the base fails at the head.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pr19776_common as C  # noqa: E402

TITLE = "PR 19776 on Linux gfx1151: the Windows carve-out path stays inert"
MODE = "regression"
NEEDS = ["rocm", "gpu", "integrated_gpu"]


def gates(obs: dict) -> list:
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        for sc in ("real", "ramhold", "reporter"):
            c = C.cell(o, sc)
            t = c.get("torch") or {}
            ok = c.get("status") == "ok" and bool(t.get("hip")) and t.get("cuda_available")
            out.append((f"{name}/{sc} cell ran on ROCm torch", bool(ok),
                        f"status={c.get('status')} err={c.get('error')} torch={t.get('version')} hip={t.get('hip')}"))
            out.append((f"{name}/{sc} torch probe sized the APU", C.usable(o, sc) is not None,
                        f"rows={C.call(o, sc).get('value')}"))
        rh = C.call(o, "ramhold")
        binds = (rh.get("hip_free_mib") or 0) > (rh.get("avail_before_mib") or 10**9)
        out.append((f"{name} ramhold made the RAM cap bind", binds,
                    f"hip_free={rh.get('hip_free_mib')} avail={rh.get('avail_before_mib')}"))
        p = o.get("pytest") or {}
        out.append((f"{name} pytest ran", p.get("rc") in (0, 1), f"rc={p.get('rc')} n_passed={p.get('n_passed')}"))
    hd = obs.get("head") or {}
    out.append(("head has the new reader", bool(C.cell(hd, "real").get("has_new_reader")),
                f"has_new_reader={C.cell(hd, 'real').get('has_new_reader')}"))
    return out


def table(obs: dict) -> str:
    return C.row_table(obs)


def _formula_ok(o: dict, sc: str):
    out = []
    for i, c in enumerate(C.cell(o, sc).get("get_gpu_memory_torch") or []):
        u = (c.get("value") or [[None, None]])[0][1] if c.get("value") else None
        rng = c.get("ram_cap_usable_mib")
        if u is None or not rng:
            out.append(f"{sc}[{i}] missing")
            continue
        if not (min(rng) - C.TOL <= u <= max(rng) + C.TOL):
            out.append(f"{sc}[{i}] usable {u} outside base formula {rng}")
    return out


def head_is_worse(base: dict, head: dict):
    bad = []
    for sc in ("real", "ramhold", "reporter"):
        c = C.cell(head, sc)
        if C.reader_value(head, sc) is not None:
            bad.append(f"{sc}: reader returned {C.reader_value(head, sc)} off Windows")
        if (C.reader_seconds(head, sc) or 0) > 0.05:
            bad.append(f"{sc}: reader took {C.reader_seconds(head, sc)} s off Windows")
        if c.get("carve_out_reads_total"):
            bad.append(f"{sc}: {c.get('carve_out_reads_total')} carve-out reads")
        if c.get("powershell_spawns_total"):
            bad.append(f"{sc}: PowerShell spawned")
        bad += _formula_ok(head, sc)
    rp = C.usable(head, "reporter")
    if rp is not None and rp > C.REPORTER_AVAIL - 1024 + C.TOL:
        bad.append(f"reporter: head usable {rp} above the 17002 MiB RAM cap off Windows")
    b, h = set(C.pytest_failed(base)), set(C.pytest_failed(head))
    new = sorted(h - b)
    if new:
        bad.append("newly failing tests: " + ", ".join(new))
    # Also sanity: the base itself follows the formula (else the comparison means nothing).
    base_bad = sum((_formula_ok(base, sc) for sc in ("real", "ramhold", "reporter")), [])
    detail = (f"base formula deviations: {base_bad or 'none'}; base failing={sorted(b) or 'none'}; "
              f"head failing={sorted(h) or 'none'}")
    return bool(bad), ("; ".join(bad) + "; " + detail) if bad else detail
