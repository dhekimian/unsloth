"""Criteria (unsloth-zoo GKD fused_linear_jsd with a -inf head bias), gfx1151 ROCm, base vs head.
Pairs with probes/zoo_g504_probe.py.

Regression mode. Head is WORSE than base when any of:
  * a test failing at the head was not failing at the base (by id; the new test file is head-only, so any failure in
    it counts against the head)
  * a head -inf bias cell has a NaN in the loss or a gradient, a finite-divergence cell is off the fp64 oracle
    (loss rel 1e-4 fp32 / 2e-2 half, hidden grad rel 1e-3 fp32 / 5e-2 half), a genuinely infinite cell has a NaN loss or is
    not > 1e30 (its half gradients may overflow), or a masked student head row / bias got a nonzero gradient
Gates: venv on HIP gfx1151; each state imported its own unsloth_zoo; pytest ran and collected in both states; the
head executed the new tests (not skipped); the -inf cells ran on gfx1151 in both states, every Triton-route cell
launched the Triton JSD (triton_calls > 0) and nothing fell back (broken empty).
"""

from __future__ import annotations

TITLE = "unsloth-zoo GKD fused_linear_jsd with a -inf head bias on gfx1151 ROCm, base vs head"
MODE = "regression"
NEEDS = ["rocm", "gpu", "nvidia", "exclusive_gpu"]
_RAN = (0, 1)
NEW_TEST = "test_fused_linear_jsd_neg_inf_bias"


def _cells(o):
    return list(((o or {}).get("neginf") or {}).get("cells") or [])


def _nan(c):
    return int(bool(c.get("loss_nan"))) + (c.get("hgrad_nan") or 0) + (c.get("wgrad_nan") or 0) + (c.get("bgrad_nan") or 0)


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
        ni = o.get("neginf") or {}
        dev = ni.get("_device") or {}
        cells = _cells(o)
        tri = [c for c in cells if c.get("path") == "triton"]
        out.append((f"{name} -inf cells ran on gfx1151 with the Triton JSD engaged",
                    len(tri) > 0 and str(dev.get("arch") or "").startswith("gfx1151")
                    and all((c.get("triton_calls") or 0) > 0 and not c.get("broken") for c in tri),
                    f"rc={ni.get('rc')} cells {len(cells)} triton {len(tri)} device {dev} "
                    f"no-launch {sum(1 for c in tri if not c.get('triton_calls'))} {str(ni.get('log_tail'))[-400:]}"))
    hp = (obs.get("head") or {}).get("pytest") or {}
    ran = [t for t in (hp.get("passed") or []) + (hp.get("failed") or []) + (hp.get("errors") or []) if NEW_TEST in t]
    out.append(("head executed the new -inf bias tests (not skipped)", len(ran) > 0,
                f"{len(ran)} executed; skipped reasons {sorted(set(v for k, v in (hp.get('skipped') or {}).items() if NEW_TEST in k))[:3]}"))
    return out


def _bad(c):
    half = "float32" not in str(c.get("dtype"))
    if c.get("infinite"):
        # A genuinely infinite divergence: the loss must be huge and not NaN; its half gradients may overflow.
        return None if not c.get("loss_nan") and (c.get("loss") or 0) > 1e30 else "infinite cell NaN or not > 1e30"
    if _nan(c):
        return "NaN"
    if not (c.get("loss_rel") is not None and c["loss_rel"] <= (2e-2 if half else 1e-4)):
        return f"loss rel {c.get('loss_rel')}"
    if not (c.get("hgrad_abserr") is not None
            and c["hgrad_abserr"] <= (5e-2 if half else 1e-3) * (c.get("hgrad_scale") or 0) + (1e-6 if half else 0.0)):
        return f"hgrad rel {c.get('hgrad_rel')}"
    for k in ("masked_w_rows_grad_max", "masked_b_grad_max"):
        if c.get(k) not in (None, 0.0):
            return f"{k} {c.get(k)}"
    return None


def head_is_worse(base, head):
    problems, notes = [], []
    for c in _cells(head):
        why = _bad(c)
        if why:
            problems.append(f"head {c.get('path')} {c.get('dtype')} {c.get('case')} beta {c.get('beta')} "
                            f"train {c.get('train_head')}: {why}")
    bc = _cells(base)
    notes.append(f"base -inf cells with NaN: {sum(1 for c in bc if _nan(c))} of {len(bc)}; "
                 f"head: {sum(1 for c in _cells(head) if _nan(c))} of {len(_cells(head))}")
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
        return True, "; ".join(problems[:40])
    return False, "; ".join(notes)


def table(obs):
    rows = ["| state | path | dtype | case | beta | train head | NaN | loss | loss rel | hgrad rel | masked w grad |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for c in _cells(obs.get(name)):
            rows.append(f"| {name} | {c.get('path')} | {c.get('dtype')} | {c.get('case')} | {c.get('beta')} | "
                        f"{c.get('train_head')} | {_nan(c)} | {c.get('loss')} | {c.get('loss_rel')} | {c.get('hgrad_rel')} | "
                        f"{c.get('masked_w_rows_grad_max')} |")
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
