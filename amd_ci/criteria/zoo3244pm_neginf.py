#!/usr/bin/env python3
"""Criteria (unsloth-zoo #3244 post merge: d8abecf vs parent 0111fbae): Triton fused-linear entropy with a -inf LM head
bias gives finite entropy / logp / grads; finite inputs unchanged bitwise. Pairs with probes/zoo3244pm_probe.py.

Regression mode (base = parent, head = merge). The head is worse when:
  - its -inf bias cell has any NaN in entropy / logp / hidden grad / head grad, an error vs the fp64 oracle above the
    dtype bound relative to max(|ref|, 1) (entropy and logp: fp32 1e-4, fp16 1e-2, bf16 5e-2; grads: fp32 8e-4,
    fp16 4e-2, bf16 2e-1; ROCm keeps half logits for half heads), a nonzero gradient on a masked head row, or a case
    that raised
  - any finite-input cell's logp / ent / hidden grad / head grad bytes differ from the base, or the head raised there
  - a test failing at the head was not failing at the base (by id; the new test file runs at both states)
  - any new-test case fails at the head
Gates: ROCm torch on gfx1151 and Triton importable; each state imported its own fused_linear.py; fix presence matches
the state; the cell finished with Triton engaged (CALLS triton > 0, torch unchanged, _TRITON_BROKEN empty); 18
-inf cases and >= 8 finite cells; both test files ran to completion (no timeout) and collected; the base shows the
defect (NaN in its -inf cell and >= 1 new-test failure), so the comparison is not vacuous.
"""
from __future__ import annotations

TITLE = "unsloth-zoo #3244 (d8abecf vs parent 0111fbae): fused-linear entropy with a -inf head bias, finite inputs unchanged"
MODE = "regression"
NEEDS = ["rocm", "gpu", "windows", "nvidia", "exclusive_gpu"]
NEWTEST = "test_fused_linear_neg_inf_bias_entropy"
OLDTEST = "test_fused_linear::"
TOL = {"fp32": 1e-4, "fp16": 1e-2, "bf16": 5e-2}
GTOL = {"fp32": 8e-4, "fp16": 4e-2, "bf16": 2e-1}


def _cell(o):
    return (o or {}).get("cell") or {}


def _cases(o):
    return ((o or {}).get("test") or {}).get("cases") or {}


def _bad_ids(o, frag = ""):
    return {t for t, c in _cases(o).items() if c.get("outcome") in ("failed", "error") and frag in t}


def _norm(p):
    return str(p or "").replace("\\", "/").lower()


def _nan_total(o):
    tot = 0
    for c in (_cell(o).get("neginf") or {}).values():
        for k in ("ent_nan", "lp_nan", "hgrad_nan", "wgrad_nan"):
            v = c.get(k)
            tot += v if isinstance(v, int) else 0
    return tot


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        c = _cell(o)
        v = o.get("venv") or {}
        out.append((f"{name} environment built", bool(v) and not v.get("error"),
                    f"{v.get('error') or ''} {str(v.get('log_tail') or '')[-600:]} env {v.get('env')} {v.get('pip_list')}"))
        out.append((f"{name} ROCm torch on gfx1151, Triton importable",
                    bool(c.get("hip")) and bool(c.get("gpu")) and str(c.get("arch") or "").startswith("gfx1151")
                    and bool(c.get("triton")) and c.get("has_triton_flag") is True,
                    f"torch {c.get('torch')} hip {c.get('hip')} {c.get('device')} {c.get('arch')} triton {c.get('triton')} "
                    f"{c.get('triton_error') or ''} _HAS_TRITON {c.get('has_triton_flag')}"))
        ckp, f = _norm(o.get("checkout")), _norm(c.get("fused_linear_file"))
        out.append((f"{name} imported its own fused_linear.py", bool(f) and bool(ckp) and f.startswith(ckp),
                    f"{c.get('fused_linear_file') or (str(c.get('error')) + str(c.get('traceback'))[-600:])}"))
        out.append((f"{name} fix presence matches the state", o.get("fix_in_tree") is (name == "head"),
                    f"fix_in_tree={o.get('fix_in_tree')} commit {str(o.get('head_commit'))[:10]}"))
        ni, fi = c.get("neginf") or {}, c.get("finite") or {}
        out.append((f"{name} cell finished with Triton engaged",
                    c.get("stage") == "done" and (c.get("triton_calls") or 0) > 0 and c.get("torch_calls") == 0
                    and c.get("triton_broken") == [] and len(ni) == 18 and len(fi) >= 8,
                    f"stage {c.get('stage')} rc {c.get('rc')} triton calls {c.get('triton_calls')} torch calls "
                    f"{c.get('torch_calls')} broken {c.get('triton_broken')} neginf {len(ni)} finite {len(fi)} "
                    f"{str(c.get('log_tail') or '')[-500:] if c.get('stage') != 'done' else ''}"))
        t = (o.get("test") or {}).get("per_file") or {}
        ok = all((t.get(k) or {}).get("rc") in (0, 1) and (t.get(k) or {}).get("n", 0) > 0
                 for k in ("tests/test_fused_linear_neg_inf_bias_entropy.py", "tests/test_fused_linear.py"))
        out.append((f"{name} both test files ran to completion and collected", ok,
                    "; ".join(f"{k}: rc={x.get('rc')} n={x.get('n')} {x.get('counts')}" for k, x in t.items())
                    + ("" if ok else " " + " | ".join(str(x.get("tail"))[-400:] for x in t.values()))))
    b = obs.get("base") or {}
    out.append(("base shows the defect (NaN in -inf cell, new tests fail)",
                _nan_total(b) > 0 and len(_bad_ids(b, NEWTEST)) > 0,
                f"base NaN total {_nan_total(b)}; base new-test failures {len(_bad_ids(b, NEWTEST))}"))
    return out


def _dn(key):
    return key.split("|")[0]


def problems(base, head):
    bad = []
    for k, c in (_cell(head).get("neginf") or {}).items():
        if "error" in c:
            bad.append(f"neginf {k}: raised {c['error'][:200]}")
            continue
        dn = _dn(k)
        nans = {x: c.get(x) for x in ("ent_nan", "lp_nan", "hgrad_nan", "wgrad_nan") if c.get(x)}
        if nans:
            bad.append(f"neginf {k}: NaN {nans}")
        for q, tol in (("ent", TOL[dn]), ("lp", TOL[dn]), ("hgrad", GTOL[dn]), ("wgrad", GTOL[dn])):
            e, s = c.get(f"{q}_err"), c.get(f"{q}_scale")
            if q == "wgrad" and k.endswith("trainFalse"):
                continue
            if e is None or s is None or not (e <= tol * s):
                bad.append(f"neginf {k}: {q} err {e} > {tol} * {s}")
        if k.endswith("trainTrue") and c.get("wgrad_masked_absmax") != 0.0:
            bad.append(f"neginf {k}: masked head rows grad {c.get('wgrad_masked_absmax')}")
        if c.get("torch_calls_delta"):
            bad.append(f"neginf {k}: torch fallback ran")
    bf, hf = _cell(base).get("finite") or {}, _cell(head).get("finite") or {}
    for k, h in hf.items():
        b = bf.get(k) or {}
        if "error" in h:
            bad.append(f"finite {k}: head raised {h['error'][:200]}")
            continue
        if "error" in b or not b:
            bad.append(f"finite {k}: base raised or missing, cannot compare")
            continue
        d = [x for x in ("logp", "ent", "hgrad", "wgrad") if h.get(x) != b.get(x)]
        if d:
            bad.append(f"finite {k}: {','.join(d)} differ bitwise from base")
    if set(bf) - set(hf):
        bad.append(f"finite: head missing {sorted(set(bf) - set(hf))}")
    bb, hb = _bad_ids(base), _bad_ids(head)
    for t in sorted(hb - bb):
        bad.append(f"test {t} fails at head only")
    for t in sorted(_bad_ids(head, NEWTEST)):
        if t in bb:
            bad.append(f"new test {t} still fails at head")
    return bad


def head_is_worse(base, head):
    p = problems(base, head)
    if p:
        return True, "; ".join(p)
    fixed = sorted(_bad_ids(base) - _bad_ids(head))
    return False, (f"-inf cell finite and within dtype bounds at the merge (base NaN total {_nan_total(base)}, head "
                   f"{_nan_total(head)}); finite cells bitwise equal; fixed at merge: {len(fixed)} test ids; "
                   f"test_fused_linear.py failing ids base {sorted(_bad_ids(base, OLDTEST))} head {sorted(_bad_ids(head, OLDTEST))}")


def table(obs):
    bo, ho = _cell(obs.get("base")).get("neginf") or {}, _cell(obs.get("head")).get("neginf") or {}
    L = ["| -inf case | base NaN ent/lp/hgrad/wgrad | head NaN ent/lp/hgrad/wgrad | head ent err/scale | head lp err/scale | "
         "head hgrad err/scale | head wgrad err/scale | head masked-row wgrad max |", "|---|---|---|---|---|---|---|---|"]

    def n4(c):
        return "/".join(str(c.get(x, c.get("error", "?")[:40] if "error" in c else "?")) for x in ("ent_nan", "lp_nan", "hgrad_nan", "wgrad_nan"))

    def es(c, q):
        e, s = c.get(f"{q}_err"), c.get(f"{q}_scale")
        return f"{e:.3g}/{s:.3g}" if isinstance(e, float) and isinstance(s, float) else f"{e}/{s}"

    for k in sorted(set(bo) | set(ho)):
        b, h = bo.get(k) or {}, ho.get(k) or {}
        L.append(f"| {k} | {n4(b)} | {n4(h)} | {es(h, 'ent')} | {es(h, 'lp')} | {es(h, 'hgrad')} | {es(h, 'wgrad')} | "
                 f"{h.get('wgrad_masked_absmax')} |")
    bf, hf = _cell(obs.get("base")).get("finite") or {}, _cell(obs.get("head")).get("finite") or {}
    L += ["", "| finite cell | logp | ent | hgrad | wgrad | head finite |", "|---|---|---|---|---|---|"]
    for k in sorted(set(bf) | set(hf)):
        b, h = bf.get(k) or {}, hf.get(k) or {}
        eq = ["n/a" if h.get(x) is None and b.get(x) is None else str(h.get(x) == b.get(x)) for x in ("logp", "ent", "hgrad", "wgrad")]
        L.append(f"| {k} | " + " | ".join(eq) + f" | {h.get('finite', h.get('error'))} |")
    L.append("")
    for name in ("base", "head"):
        o = obs.get(name) or {}
        c = _cell(o)
        L.append(f"- {name}: fused_linear.__file__ {c.get('fused_linear_file')}; torch {c.get('torch')} hip {c.get('hip')} "
                 f"triton {c.get('triton')} {c.get('device')} {c.get('arch')}; CALLS triton +{c.get('triton_calls')} torch "
                 f"+{c.get('torch_calls')}; _TRITON_BROKEN {c.get('triton_broken')}; new test copied from merge: "
                 f"{bool(o.get('newtest_copied_from_merge'))}")
        for t, x in ((o.get("test") or {}).get("per_file") or {}).items():
            L.append(f"  - pytest {t}: rc={x.get('rc')} {x.get('counts')}")
        for t, x in sorted(_cases(o).items()):
            if x.get("outcome") in ("failed", "error"):
                L.append(f"  - {x.get('outcome')} `{t}`: {' '.join(str(x.get('message')).split())[:260]}")
    if obs.get("base") and obs.get("head"):
        p = problems(obs["base"], obs["head"])
        L += ["", "Head problems: " + ("; ".join(p) if p else "none")]
    return "\n".join(L)
