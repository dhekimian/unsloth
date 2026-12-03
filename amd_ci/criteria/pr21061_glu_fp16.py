#!/usr/bin/env python3
"""Criteria (unsloth #21061, merged as 8508cf9d5f, parent cf30fa0f5a): SwiGLU / GeGLU backward Triton kernels keep
dg = DW * g in fp32 for fp16 inputs; bf16 / fp32 must be unchanged.

Regression mode (post merge: base = parent, head = merge). The head is worse when:
  - any bf16 or fp32 kernel output (h, df, de; random and overflow sets) differs bitwise from the base
  - any kernel call that ran at the base fails at the head
  - the head has a non-finite fp16 de where the fp64 reference is representable (the fix not effective)
  - a non-finite output appears at the head on the random set
  - a pytest id that did not fail at the base fails or errors at the head (PR tests are run against base code too)
Gates: ROCm torch with a GPU and triton importable; each cell imported its own checkout's unsloth; the fix is in the
head tree and not in the base; the kernels ran at both states; pytest collected at both; the base shows the defect
(fp16 non-finite de where representable > 0), so the probe is not vacuous.
"""
from __future__ import annotations

TITLE = "unsloth #21061 (8508cf9d5f vs parent cf30fa0f5a): GLU backward fp16 dg in fp32; bf16/fp32 unchanged"
MODE = "regression"
NEEDS = ["rocm", "gpu", "windows", "nvidia", "exclusive_gpu"]
KINDS = ("swiglu", "geglu_exact", "geglu_approx", "swiglu_traced")


def _cases(o):
    return ((o or {}).get("test") or {}).get("cases") or {}


def _cell(o):
    return (o or {}).get("cell") or {}


def _fp16_bad(o, kinds = KINDS):
    ov = _cell(o).get("overflow") or {}
    return {k: (ov.get(f"fp16|{k}") or {}).get("nonfinite_de_where_ref_representable") for k in kinds}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        c = _cell(o)
        out.append((f"{name} ROCm torch with a GPU", bool(c.get("hip")) and bool(c.get("gpu")),
                    f"torch {c.get('torch')} hip {c.get('hip')} gpu {c.get('gpu')} {c.get('device')}"))
        out.append((f"{name} triton importable", bool(c.get("triton")), f"triton {c.get('triton')} {c.get('triton_error') or ''}"))
        ckp = str(o.get("checkout") or "").replace("\\", "/").lower()
        uf = str(c.get("unsloth_file") or "").replace("\\", "/").lower()
        out.append((f"{name} cell imported its own unsloth", bool(uf) and bool(ckp) and uf.startswith(ckp),
                    uf or f"stage {c.get('stage')} {str(c.get('error') or c.get('stderr_tail'))[-400:]}"))
        out.append((f"{name} fix presence matches the state", o.get("fix_in_tree") is (name == "head"),
                    f"fix_in_tree={o.get('fix_in_tree')} commit {str(o.get('head_commit'))[:10]}"))
        out.append((f"{name} kernels ran", c.get("stage") == "done" and (c.get("kernel_calls_ok") or 0) > 0,
                    f"stage {c.get('stage')} ok {c.get('kernel_calls_ok')} failed {c.get('kernel_calls_failed')}"))
        t = o.get("test") or {}
        nt = [k for k in _cases(o) if "test_glu_fp16_backward_overflow" in k]
        out.append((f"{name} PR test file ran to completion and collected", t.get("newtest_rc") in (0, 1) and len(nt) > 0,
                    f"newtest rc={t.get('newtest_rc')} cases={len(nt)} all files: {str(t.get('tail'))[-400:]} timeouts {t.get('timeouts')}"))
    b = _fp16_bad(obs.get("base"), ("swiglu", "geglu_exact", "geglu_approx"))
    out.append(("base shows the fp16 overflow (non-finite de where representable > 0)",
                any(isinstance(v, int) and v > 0 for v in b.values()), str(b)))
    return out


def problems(base, head):
    bad = []
    bc, hc = _cell(base), _cell(head)
    for sect in ("random", "overflow"):
        bs, hs = bc.get(sect) or {}, hc.get(sect) or {}
        for key, h in hs.items():
            b = bs.get(key) or {}
            if "error" in h:
                if "error" not in b:
                    bad.append(f"{sect} {key}: head raised {h['error'][:200]}")
                continue
            if key.startswith(("bf16|", "fp32|")) and "error" not in b:
                diff = [x for x in ("h", "df", "de") if h.get(x) != b.get(x)]
                if diff:
                    bad.append(f"{sect} {key}: {','.join(diff)} differ bitwise from base")
            if sect == "random" and h.get("finite") is not True and b.get("finite") is True:
                bad.append(f"random {key}: non-finite at head only")
        missing = set(bs) - set(hs)
        if missing:
            bad.append(f"{sect}: head missing {sorted(missing)[:5]}")
    for k, v in _fp16_bad(head).items():
        if v != 0:
            bad.append(f"fp16 {k}: head non-finite de where representable = {v}")
    bcs, hcs = _cases(base), _cases(head)
    for t, c in hcs.items():
        if c.get("outcome") in ("failed", "error") and (bcs.get(t) or {}).get("outcome") not in ("failed", "error"):
            bad.append(f"test {t.split('::')[-1]} {c.get('outcome')} at head" + ("" if t in bcs else " (new at head)"))
    return bad


def head_is_worse(base, head):
    p = problems(base, head)
    return (True, "; ".join(p)) if p else (False, "bf16/fp32 bitwise unchanged, fp16 de finite at the merge, no new test failures")


def table(obs):
    lines = ["| dtype | kernel | base non-finite de (where ref representable) | head | cases | base total non-finite | head total | head max rel err (e>=-4) | de bitwise base==head |",
             "|---|---|---|---|---|---|---|---|---|"]
    bo, ho = _cell(obs.get("base")).get("overflow") or {}, _cell(obs.get("head")).get("overflow") or {}
    for key in sorted(set(bo) | set(ho)):
        b, h = bo.get(key) or {}, ho.get(key) or {}
        dn, k = key.split("|")
        lines.append(f"| {dn} | {k} | {b.get('nonfinite_de_where_ref_representable', b.get('error'))} | "
                     f"{h.get('nonfinite_de_where_ref_representable', h.get('error'))} | {h.get('cases_representable')} | "
                     f"{b.get('nonfinite_de_total')} | {h.get('nonfinite_de_total')} | {h.get('max_rel_err_e_ge_-4')} | "
                     f"{b.get('de') == h.get('de') if b and h else None} |")
    br, hr = _cell(obs.get("base")).get("random") or {}, _cell(obs.get("head")).get("random") or {}
    lines += ["", "| random set dtype | cells | h,df,de bitwise base==head | head finite |", "|---|---|---|---|"]
    for dn in ("bf16", "fp16", "fp32"):
        ks = [k for k in hr if k.startswith(dn + "|")]
        eq = sum(1 for k in ks if all((hr[k].get(x) == (br.get(k) or {}).get(x)) for x in ("h", "df", "de")) and "error" not in hr[k])
        fin = sum(1 for k in ks if hr[k].get("finite"))
        lines.append(f"| {dn} | {len(ks)} | {eq}/{len(ks)} | {fin}/{len(ks)} |")
    lines.append("")
    for name in ("base", "head"):
        o = obs.get(name) or {}
        c = _cell(o)
        lines.append(f"- {name}: unsloth.__file__ {c.get('unsloth_file')}; torch {c.get('torch')} hip {c.get('hip')} triton "
                     f"{c.get('triton')} device {c.get('device')}; kernel calls ok {c.get('kernel_calls_ok')} failed "
                     f"{c.get('kernel_calls_failed')}; new test copied from head: {bool(o.get('newtest_copied_from_head'))}")
        cs = _cases(o)
        n = {k: sum(1 for x in cs.values() if x.get("outcome") == k) for k in ("passed", "failed", "error", "skipped")}
        lines.append(f"- {name} pytest {(o.get('test') or {}).get('present')}: {n}; per file: {(o.get('test') or {}).get('tail')}; timed out: {(o.get('test') or {}).get('timeouts')}")
        for t, x in sorted(cs.items()):
            if x.get("outcome") in ("failed", "error"):
                lines.append(f"  - {x.get('outcome')} `{t}`: {' '.join(x.get('message', '').split())[:240]}")
        skips = sorted({' '.join(x.get('message', '').split())[:120] for x in cs.values() if x.get("outcome") == "skipped"})
        if skips:
            lines.append(f"  - skip reasons: {skips[:4]}")
    if obs.get("base") and obs.get("head"):
        p = problems(obs["base"], obs["head"])
        lines += ["", "Head problems: " + ("; ".join(p) if p else "none")]
    return "\n".join(lines)
