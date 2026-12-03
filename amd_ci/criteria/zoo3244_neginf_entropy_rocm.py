"""Criteria (unsloth-zoo PR 3244, Triton fused-linear entropy with a -inf LM head bias), gfx1151 ROCm, base vs head.
Pairs with probes/zoo3244_probe.py.

Regression mode. Head is WORSE than base when any of:
  * a test failing at the head was not failing at the base (by id; the new test file is head-only, so any failure in
    it counts against the head)
  * the head's -inf bias cell has a NaN in entropy / logp / hidden grad, or its entropy is off the fp64 oracle by
    more than 1e-3 (bf16 / fp16 included), or a masked head row got a nonzero gradient
Gates: venv on HIP gfx1151; each state imported its own unsloth_zoo; pytest ran and collected in both states; the
head executed the new tests (not skipped); the -inf cell ran on gfx1151 in both states with the Triton kernels
engaged (CALLS['triton'] > 0, CALLS['torch'] == 0).
"""

from __future__ import annotations

TITLE = "unsloth-zoo PR 3244 (fused-linear entropy, -inf head bias) on gfx1151 ROCm, base vs head"
MODE = "regression"
NEEDS = ["rocm", "gpu", "nvidia", "exclusive_gpu"]
_RAN = (0, 1)
NEW_TEST = "test_fused_linear_neg_inf_bias_entropy"


def _cases(o):
    return {k: v for k, v in ((o or {}).get("neginf") or {}).items() if not k.startswith("_") and isinstance(v, dict)}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        v = o.get("venv") or {}
        env = v.get("env") or {}
        out.append((f"{name} venv on HIP gfx1151",
                    not v.get("error") and bool(env.get("hip")) and str(env.get("arch") or "").startswith("gfx1151")
                    and env.get("cuda_available") is True,
                    f"{v.get('error') or ''} {env} {str(v.get('log_tail') or '')[-300:]}"))
        ck = str(o.get("checkout") or "<none>")
        f = str(o.get("unsloth_zoo_file") or "")
        out.append((f"{name} imported its own unsloth_zoo", bool(f) and f.startswith(ck),
                    f"{f or str(o.get('unsloth_zoo_import_error'))[-500:]}"))
        p = o.get("pytest") or {}
        n = (p.get("n_passed") or 0) + (p.get("n_failed") or 0) + (p.get("n_skipped") or 0)
        out.append((f"{name} pytest ran and collected", p.get("rc") in _RAN and n > 0,
                    f"rc={p.get('rc')} passed {p.get('n_passed')} failed {p.get('n_failed')} skipped {p.get('n_skipped')} "
                    f"{str(p.get('stderr_tail') or '')[-300:]}"))
        ni = (o.get("neginf") or {})
        calls = ni.get("_calls") or {}
        dev = ni.get("_device") or {}
        out.append((f"{name} -inf cell ran on gfx1151 with Triton engaged",
                    len(_cases(o)) > 0 and str(dev.get("arch") or "").startswith("gfx1151")
                    and (calls.get("triton") or 0) > 0 and (calls.get("torch") or 0) == 0,
                    f"rc={ni.get('rc')} cases {len(_cases(o))} device {dev} calls {calls} {str(ni.get('log_tail'))[-400:]}"))
    hp = (obs.get("head") or {}).get("pytest") or {}
    ran = [t for t in (hp.get("passed") or []) + (hp.get("failed") or []) + (hp.get("errors") or []) if NEW_TEST in t]
    out.append(("head executed the new -inf bias tests (not skipped)", len(ran) > 0,
                f"{len(ran)} executed; skipped reasons {sorted(set(v for k, v in (hp.get('skipped') or {}).items() if NEW_TEST in k))[:3]}"))
    return out


def _nan(c):
    return (c.get("ent_nan") or 0) + (c.get("lp_nan") or 0) + (c.get("hgrad_nan") or 0)


def head_is_worse(base, head):
    problems, notes = [], []
    for k, c in _cases(head).items():
        bad = _nan(c) > 0 or not (c.get("ent_maxerr") is not None and c["ent_maxerr"] <= 1e-3) \
            or (c.get("wgrad_masked_absmax") not in (None, 0.0))
        (problems if bad else notes).append(f"head {k}: nan {_nan(c)} ent err {c.get('ent_maxerr')} "
                                             f"hgrad err {c.get('hgrad_maxerr')} masked wgrad {c.get('wgrad_masked_absmax')}")
    notes.append(f"base -inf cell NaN total {sum(_nan(c) for c in _cases(base).values())} over {len(_cases(base))} cases")
    bp, hp = (base or {}).get("pytest") or {}, (head or {}).get("pytest") or {}
    bbad = set(bp.get("failed") or []) | set(bp.get("errors") or [])
    hbad = set(hp.get("failed") or []) | set(hp.get("errors") or [])
    new = sorted(hbad - bbad)
    if new:
        problems.append(f"failing at head only: {new}")
    notes.append(f"fixed at head: {sorted(bbad - hbad)[:12]}")
    notes.append(f"failing at both (pre-existing): {sorted(hbad & bbad)}")
    for name, p in (("base", bp), ("head", hp)):
        notes.append(f"{name} pytest {p.get('n_passed')}/{p.get('n_failed')}/{p.get('n_skipped')} (passed/failed/skipped)")
    if problems:
        return True, "; ".join(problems)
    return False, "; ".join(notes)


def table(obs):
    rows = ["| state | case | ent NaN | logp NaN | hgrad NaN | ent err vs fp64 | masked wgrad |", "|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for k, c in _cases(obs.get(name)).items():
            rows.append(f"| {name} | {k} | {c.get('ent_nan')} | {c.get('lp_nan')} | {c.get('hgrad_nan')} | "
                        f"{c.get('ent_maxerr')} | {c.get('wgrad_masked_absmax')} |")
    rows += ["", "| state | pytest passed | failed | skipped | failing tests |", "|---|---|---|---|---|"]
    for name in ("base", "head"):
        p = (obs.get(name) or {}).get("pytest") or {}
        bad = sorted(set(p.get("failed") or []) | set(p.get("errors") or []))
        rows.append(f"| {name} | {p.get('n_passed')} | {p.get('n_failed')} | {p.get('n_skipped')} | {', '.join(bad) or 'none'} |")
    for name in ("base", "head"):
        p = (obs.get(name) or {}).get("pytest") or {}
        for t, m in sorted((p.get("fail_msgs") or {}).items()):
            rows.append(f"{name} FAIL `{t}`: {m[:400]!r}")
    return "\n".join(rows)
