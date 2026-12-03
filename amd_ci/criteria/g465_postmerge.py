#!/usr/bin/env python3
"""Criteria G465: today's merged training changes (2026-12-02) on gfx1151, base vs head (+ open-PR arms reported).

Regression mode. base = arm `base` (unsloth + zoo before today's first listed merge), head = arm `head` (both mains).
Head is WORSE when
  - a cell that reached "done" at the base does not at the head, or ends non-finite / loss not falling,
  - a cell's final loss differs from the base's by more than max(5 x A/A spread, 0.02) (A/A = the base cell run
    twice); offload cells and GRPO are judged on finiteness and completion (GRPO losses are sampling noise),
  - off2's train-mode no_grad forward is non-finite, or differs from its eval forward by more than 2% of the logit
    scale (zoo #3209), or the offload run did not swap any layer (swap_indices empty) at the head,
  - a test ID that passed at the base fails / errors at the head, a test file crashes at the head and not the base,
  - a head-only (new) test fails: reported as a finding and counted as WORSE (a new test red on gfx1151 is a
    regression of the platform until root-caused).
Open-PR arms (pr*) are judged by the same rules against the head arm and REPORTED in the table; they do not
change the verdict (they are not merged).
"""
from __future__ import annotations

TITLE = "G465: 2026-12-02 merged training changes on gfx1151 (GGUF packed LoRA, offload_layers, GRPO, module-head CE, zoo tests)"
MODE = "regression"
NEEDS = ["rocm", "gpu", "windows", "windows_rocm_wddm", "nvidia", "multi_gpu", "discrete_gpu", "exclusive_gpu"]
LOSS_CELLS = ("gguf_pf", "gguf_np", "off0", "off2")


def _arms(o):
    return (o or {}).get("arms") or {}


def _arm(obs, state, name):
    return _arms(obs.get(state)).get(name) or {}


def gates(obs):
    out = []
    for st, name in (("base", "base"), ("head", "head")):
        o = obs.get(st) or {}
        env = ((o.get("env") or {}).get("env") or {})
        out.append((f"{st}: environment on gfx1151 HIP torch",
                    "gfx1151" in str(env.get("arch")) and bool(env.get("hip")) and not (o.get("env") or {}).get("error"),
                    str({k: env.get(k) for k in ("torch", "hip", "arch", "transformers", "trl", "peft")})[:300]
                    + " " + str((o.get("env") or {}).get("error") or "")[:300]))
        out.append((f"{st}: model download", o.get("download_rc") == 0, str(o.get("download_tail"))[-200:]))
        a = _arm(obs, st, name)
        out.append((f"{name}: arm checked out at the pinned SHAs",
                    bool(a) and a.get("unsloth_git_head") == a.get("unsloth_sha") and a.get("zoo_git_head") == a.get("zoo_sha"),
                    f"u {a.get('unsloth_git_head')} z {a.get('zoo_git_head')} {a.get('error') or ''}"))
        for c, r in (a.get("cells") or {}).items():
            v = r.get("versions") or {}
            uf = str(v.get("unsloth_file") or "").replace("\\", "/")
            zf = str(v.get("zoo_file") or "").replace("\\", "/")
            pu = str((a.get("paths") or {}).get("unsloth", "?")).replace("\\", "/")
            pz = str((a.get("paths") or {}).get("zoo", "?")).replace("\\", "/")
            if v:
                out.append((f"{name}/{c}: imported this arm's checkouts", uf.startswith(pu) and zf.startswith(pz),
                            f"{uf} | {zf} | zoo {v.get('unsloth_zoo')}"))
        for k in ("pytest_u", "pytest_z"):
            t = a.get(k) or {}
            out.append((f"{name}: {k} ran", bool(t.get("selected")), f"selected {len(t.get('selected') or [])}"))
    return out


def _ok(r):
    return r.get("stage") == "done" and (r.get("finite") is not False) and bool(r.get("ok", True) or r.get("finite"))


def _aa(base_arm, c):
    a, b = (base_arm.get("cells") or {}).get(c) or {}, (base_arm.get("cells") or {}).get(c + "@aa") or {}
    la, lb = a.get("losses") or [], b.get("losses") or []
    if not la or not lb or len(la) != len(lb):
        return None
    return max(abs(x - y) for x, y in zip(la, lb))


def _ids(t, kind):
    if kind == "bad":
        return set((t.get("failed") or []) + (t.get("errors") or []))
    return set(t.get("passed") or [])


def compare(ref, cand, base_arm, label):
    """Findings for arm `cand` judged against arm `ref`; base_arm supplies the A/A spread."""
    f = []
    rc, cc = ref.get("cells") or {}, cand.get("cells") or {}
    for c, r in rc.items():
        if "@" in c:
            continue
        h = cc.get(c)
        if h is None:
            f.append(f"{label} {c}: not run")
            continue
        if _ok(r) and not _ok(h):
            f.append(f"{label} {c}: stopped at {h.get('stage')} ({str(h.get('error'))[:300]}), ref reached done")
            continue
        if not _ok(h):
            continue
        if c in LOSS_CELLS and isinstance(r.get("losses"), list) and isinstance(h.get("losses"), list) and r["losses"] and h["losses"]:
            aa = _aa(base_arm, c)
            tol = max(5 * aa, 0.02) if aa is not None else 0.05
            d = abs(r["losses"][-1] - h["losses"][-1])
            if d > tol:
                f.append(f"{label} {c}: final loss {h['losses'][-1]:.4f} vs ref {r['losses'][-1]:.4f} (|d| {d:.4f} > tol {tol:.4f})")
            if h.get("loss_decreased") is False:
                f.append(f"{label} {c}: loss did not decrease")
        if c.startswith("gguf_") and h.get("reload_ok") is False and r.get("reload_ok") is not False:
            f.append(f"{label} {c}: adapter reload parity lost")
    off = cc.get("off2") or {}
    if off.get("stage") == "done":
        if not off.get("swap_indices") and not off.get("swap_indices_after_peft"):
            f.append(f"{label} off2: no layer swapped (offload not engaged)")
        d, s = off.get("nograd_train_vs_eval_max_abs"), off.get("eval_logit_absmax")
        if isinstance(d, (int, float)) and isinstance(s, (int, float)) and d > 0.02 * max(s, 1e-6):
            f.append(f"{label} off2: train-mode no_grad logits differ from eval by {d:.4f} (scale {s:.2f})")
    for k in ("pytest_u", "pytest_z"):
        rt, ht = ref.get(k) or {}, cand.get(k) or {}
        ref_all = _ids(rt, "bad") | _ids(rt, "ok") | set((rt.get("skipped") or {}))
        newly = sorted(_ids(ht, "bad") & _ids(rt, "ok"))
        new_tests_bad = sorted(t for t in _ids(ht, "bad") if t not in ref_all)
        crashed = sorted(set(ht.get("crashed_files") or []) - set(rt.get("crashed_files") or []))
        if newly:
            f.append(f"{label} {k}: passed at ref, failing now: {newly}")
        if new_tests_bad:
            f.append(f"{label} {k}: new tests failing: {new_tests_bad}")
        if crashed:
            f.append(f"{label} {k}: crashed files: {crashed}")
    return f


def _f(x, nd = 4):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)


def _all_arms(obs):
    out = {}
    for st in ("base", "head"):
        for n, a in _arms(obs.get(st)).items():
            out[n] = a
    return out


def table(obs):
    arms = _all_arms(obs)
    base_arm = arms.get("base") or {}
    rows = []
    for n, a in arms.items():
        rows.append(f"- arm `{n}`: unsloth {a.get('unsloth_git_head')} zoo {a.get('zoo_git_head')} {a.get('error') or ''}")
    env = (((obs.get("head") or {}).get("env") or {}).get("env") or {})
    rows += [f"- env: {env}", ""]
    rows += ["| arm | cell | stage | loss first -> last | final loss | finite | extra | train s | peak GB (indicative) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n, a in arms.items():
        for c, r in (a.get("cells") or {}).items():
            extra = ""
            if c.startswith("gguf_"):
                extra = (f"breaks {r.get('graph_breaks_total')} graphs {r.get('dynamo_unique_graphs')} reload_ok {r.get('reload_ok')} "
                         f"top1 {_f(r.get('reload_top1_agree'), 3)} packed {r.get('n_packed_linear')}")
            elif c.startswith("off"):
                extra = (f"swap {r.get('swap_indices_after_peft') or r.get('swap_indices')} ng-vs-eval {_f(r.get('nograd_train_vs_eval_max_abs'))} "
                         f"vs off0 max/mean/top1 {_f(r.get('vs_ref_max_abs'), 3)}/{_f(r.get('vs_ref_mean_abs'), 4)}/{_f(r.get('vs_ref_top1'), 3)} "
                         f"gen {str(r.get('gen_text'))[:40]!r}")
            elif c.startswith("grpo"):
                extra = f"pg layouts {r.get('pg_layouts')}/{r.get('pg_build_calls')} dropped {r.get('config_dropped')} entropy {r.get('entropy')}"
            ls = r.get("losses") or []
            rows.append(f"| {n} | {c} | {r.get('stage')} | {_f(r.get('loss_first'))} -> {_f(r.get('loss_last'))} | "
                        f"{_f(ls[-1]) if ls else '-'} | {r.get('finite')} | {extra} | {r.get('train_s')} | {r.get('peak_alloc_gb')} |")
    rows.append("")
    for c in ("gguf_pf", "off0"):
        rows.append(f"- A/A max per-step loss spread at base, {c}: {_f(_aa(base_arm, c), 5)}")
    rows += ["", "| arm | suite | passed | failed+errors | skipped | crashed files | absent files |", "|---|---|---|---|---|---|---|"]
    for n, a in arms.items():
        for k in ("pytest_u", "pytest_z"):
            t = a.get(k) or {}
            rows.append(f"| {n} | {k} | {t.get('n_passed')} | {t.get('n_failed')} | {t.get('n_skipped')} | "
                        f"{t.get('crashed_files')} | {len(t.get('absent_at_this_state') or [])} |")
    rows.append("")
    for n, a in arms.items():
        for k in ("pytest_u", "pytest_z"):
            t = a.get(k) or {}
            for tid in sorted(_ids(t, "bad")):
                rows.append(f"- {n} {k} FAILED `{tid}`: {str((t.get('fail_msgs') or {}).get(tid, ''))[:400]!r}")
        for c, r in (a.get("cells") or {}).items():
            if r.get("stage") != "done" or r.get("error"):
                rows.append(f"- {n} {c} ERROR at {r.get('stage')}: {str(r.get('error'))[:500]!r}")
                tb = str(r.get("traceback") or "")[-1500:]
                if tb:
                    rows.append("```\n" + tb + "\n```")
    head = arms.get("head") or {}
    for n, a in arms.items():
        if n.startswith("pr"):
            fs = compare(head, a, base_arm, n)
            rows.append(f"- open-PR arm `{n}` vs head: " + ("; ".join(fs) if fs else "no worse"))
    return "\n".join(rows)


def head_is_worse(base, head):
    b, h = _arms(base).get("base") or {}, _arms(head).get("head") or {}
    if not h.get("cells"):
        return True, "head arm ran no cell"
    f = compare(b, h, b, "head")
    if f:
        return True, "FAIL: " + " | ".join(f)
    return False, "PASS: every cell completes as at the base, losses within A/A tolerance, no test ID newly red, no new test red"
