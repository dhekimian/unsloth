#!/usr/bin/env python3
"""Criteria (G400 Y2, S19-A-1): the GGUF grouped tile GEMM (unsloth_zoo.gguf_kernels mm_kernel, GROUPED) on gfx1151
ROCm, zoo main (base) vs main plus the scalar expert schedule (head). Pairs with probes/g400y2_a1_probe.py.

Differential. A case is WRONG when its output is non-finite, or its relative L2 error vs the float64 oracle is
above max(4 x the bf16-weight reference's error, 2e-2), or any row is off by more than 10x the reference's worst
error on that row. A cell that faulted (non-zero rc, stage != done) is a defect too.
  base shows the defect: any WRONG case or faulted cell in the 'default' variant (the shipping launch config).
  head is fixed: both 'default' cells finished with every case right, and the new pytest file passed.
The 'warps4' variant (every launch at 4 warps) is reported, not judged: it says whether the 8-warp tile matters.
Gates: venv on HIP gfx1151; each state imported its own unsloth_zoo; every default cell launched the GROUPED tile
kernel (the fused path ran, not the chunked fallback); the head launched with SCALAR_SCHED=True and the base
without it.
"""

from __future__ import annotations

TITLE = "G400 Y2 S19-A-1: GGUF grouped tile GEMM on gfx1151, zoo main vs scalar expert schedule"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
NEW_TEST = "test_gguf_grouped_rocm_scalar_sched"


def _cells(o):
    return (o or {}).get("cells") or {}


def _wrong(c):
    if not c.get("finite"):
        return True
    return c.get("rel", 1.0) > max(4 * c.get("stock_rel", 0.0), 2e-2) or c.get("bad_rows", 0) > 0


def _cell_state(cell):
    bad = [k for k, c in (cell.get("cases") or {}).items() if _wrong(c)]
    faulted = cell.get("rc") != 0 or cell.get("stage") != "done"
    return bad, faulted


def _defect(o, variant = "default"):
    out = []
    for tag, cell in _cells(o).items():
        if not tag.startswith(variant + "_"):
            continue
        bad, faulted = _cell_state(cell)
        if faulted:
            out.append(f"{tag} FAULTED rc={cell.get('rc')} at {cell.get('current')}: {str(cell.get('log_tail'))[-300:]}")
        if bad:
            out.append(f"{tag} WRONG {len(bad)}: {bad[:6]}")
    return out


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        v = o.get("venv") or {}
        env = v.get("env") or {}
        out.append((f"{name} venv on HIP gfx1151", not v.get("error") and bool(env.get("hip"))
                    and str(env.get("arch") or "").startswith("gfx1151") and env.get("cuda_available") is True,
                    f"{v.get('error') or ''} {env} {str(v.get('log_tail') or '')[-300:]}"))
        ck = str(o.get("checkout") or "<none>")
        f = str(o.get("unsloth_zoo_file") or "")
        out.append((f"{name} imported its own unsloth_zoo", bool(f) and f.startswith(ck),
                    f"{f or o.get('unsloth_zoo_import_error')}"))
        for tag in ("default_fwd", "default_dx"):
            cell = _cells(o).get(tag) or {}
            grouped = [x for x in cell.get("launches") or [] if x.get("GROUPED")]
            out.append((f"{name} {tag} launched the grouped tile kernel on gfx1151",
                        len(grouped) > 0 and str((cell.get("device") or {}).get("arch") or "").startswith("gfx1151"),
                        f"{len(grouped)} grouped launches; device {cell.get('device')}; stage {cell.get('stage')}; "
                        f"{str(cell.get('log_tail'))[-300:]}"))
            want = name == "head"
            out.append((f"{name} {tag} SCALAR_SCHED {'on' if want else 'off'}",
                        bool(grouped) and all(bool(x.get("SCALAR_SCHED")) == want for x in grouped),
                        f"{sorted({str(x.get('SCALAR_SCHED')) for x in grouped})}"))
    return out


def base_shows_defect(base):
    return bool(_defect(base))


def head_is_fixed(head):
    if _defect(head):
        return False
    for tag in ("default_fwd", "default_dx"):
        if not (_cells(head).get(tag) or {}).get("cases"):
            return False
    p = head.get("pytest") or {}
    ran = [t for t in (p.get("passed") or []) if NEW_TEST in t]
    bad = [t for t in (p.get("failed") or []) + (p.get("errors") or []) if NEW_TEST in t]
    return bool(ran) and not bad


def table(obs):
    rows = ["| state | cell | stage / rc | cases | wrong | worst rel (stock) | BLOCK_M x warps launched |", "|" + "---|" * 7]
    for name in ("base", "head"):
        for tag, cell in sorted(_cells(obs.get(name)).items()):
            cases = cell.get("cases") or {}
            bad, faulted = _cell_state(cell)
            worst = max(cases.items(), key = lambda kv: kv[1].get("rel", 0), default = (None, {}))
            cfg = sorted({(x.get("BLOCK_M"), x.get("num_warps"), x.get("num_stages")) for x in cell.get("launches") or []})
            rows.append(f"| {name} | {tag} | {cell.get('stage')} / {cell.get('rc')} | {len(cases)} | {len(bad)} "
                        f"{bad[:3]} | {worst[0]}: {worst[1].get('rel')} ({worst[1].get('stock_rel')}) | {cfg} |")
    rows.append("")
    for name in ("base", "head"):
        d = _defect(obs.get(name), "default")
        w = _defect(obs.get(name), "warps4")
        rows.append(f"{name}: default-variant defects: {d or 'none'}; warps4-variant defects: {w or 'none'}")
        p = (obs.get(name) or {}).get("pytest") or {}
        rows.append(f"{name} pytest passed {p.get('n_passed')} failed {p.get('n_failed')} skipped {p.get('n_skipped')}; "
                    f"failing {sorted(set(p.get('failed') or []) | set(p.get('errors') or []))[:10]}")
        for t, m in sorted((p.get("fail_msgs") or {}).items())[:6]:
            rows.append(f"{name} FAIL `{t}`: {m[:400]!r}")
    v = (obs.get("head") or {}).get("venv") or {}
    rows += ["", f"env: {v.get('env')}; {v.get('pip_list')}; triton fixup {v.get('triton_fixup')}"]
    return "\n".join(rows)
