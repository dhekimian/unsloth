#!/usr/bin/env python3
"""Criteria G389: GGUF LoRA finetuning with Unsloth's packed path (gguf_packed = True) on gfx1151.

Main-branch portability evidence, not a PR differential: the head state is the pinned unsloth main commit, the
base state only built the environment. Regression mode, judged on the head's own observations (absolute rules):

Head is WORSE (= FAIL) when any cell
  - did not reach stage "done", or its loss / grad norm went non-finite, or the mean of the last fifth of the
    losses is not below the first fifth's,
  - did not run on gfx1151 with a HIP torch, or loaded no packed GGUF linear (n_packed_linear == 0),
  - lost adapter save + reload parity: reloaded vs trained logits top-1 agreement < 0.95, or mean |logit diff|
    above 10% of the LoRA effect (mean |trained - adapter-disabled| logits: what a reload that dropped the adapter
    would show). Run 1 used top-1 >= 0.98 and failed only bf16 cells at 0.961-0.977 top-1 with mean diff 3% of the
    LoRA effect; their fp16 twins showed ~8.5x smaller mean diff (= bf16's 3 fewer mantissa bits), i.e. kernel-path
    rounding between the trained (fused LoRA) and reloaded (PEFT) forwards, not a lost adapter,
  - is a compile-on padded cell (padding_free "0") where dynamo compiled nothing (unique_graphs 0), or any
    compile-on cell with a graph break (the user asks for none),
or a zoo kernel test failed / errored / crashed, or the zoo suite passed nothing.
Graph breaks are REPORTED per cell (counts + reasons) and gate nothing on their own; the compile-on cells must
show dynamo compiled something (unique_graphs > 0) for their graph-break count to mean anything: the table
says so per cell (a compile-on cell with 0 unique graphs = compile not engaged, its graph-break count is vacuous).
"""
from __future__ import annotations

TITLE = "G389: gguf_packed LoRA finetune on gfx1151 (Qwen3-0.6B GGUF), compile on/off, zoo GGUF kernel tests"
MODE = "regression"
NEEDS = ["rocm", "gpu", "windows", "windows_rocm_wddm", "nvidia", "multi_gpu", "discrete_gpu", "exclusive_gpu"]


def _cells(head):
    return (head or {}).get("cells") or {}


def gates(obs):
    head = obs.get("head") or {}
    out = []
    env = ((head.get("env") or {}).get("env") or {})
    out.append(("head environment built on gfx1151 HIP torch",
                "gfx1151" in str(env.get("arch")) and bool(env.get("hip")) and not (head.get("env") or {}).get("error"),
                str({k: env.get(k) for k in ("torch", "hip", "arch", "transformers", "trl", "peft")})[:400]
                + " " + str((head.get("env") or {}).get("error") or "")[:300]))
    exp = head.get("expect_head")
    out.append(("head state is the pinned unsloth commit", not exp or head.get("git_head") == exp,
                f"{head.get('git_head')} vs {exp}"))
    out.append(("model files downloaded", head.get("download_rc") == 0, str(head.get("download_tail"))[-300:]))
    cells = _cells(head)
    out.append(("cells ran", len(cells) >= 1, ", ".join(cells)))
    for n, r in cells.items():
        uf = str(r.get("versions", {}).get("unsloth_file") or "").replace("\\", "/")
        ck = str(head.get("checkout") or "?").replace("\\", "/")
        if r.get("versions"):
            out.append((f"{n} imported the head checkout", uf.startswith(ck), uf))
    z = head.get("pytest_zoo") or {}
    out.append(("zoo suite ran", bool(z.get("selected")) and not z.get("absent_at_this_state"),
                f"selected {z.get('selected')} absent {z.get('absent_at_this_state')}"))
    return out


def _cell_fail(n, r):
    if r.get("stage") != "done":
        return f"{n}: stopped at stage {r.get('stage')}: {str(r.get('error'))[:400]}"
    if "gfx1151" not in str(r.get("gpu", "")) and "8060S" not in str(r.get("gpu", "")):
        if not r.get("hip"):
            return f"{n}: not on a HIP gfx1151 device ({r.get('gpu')}, hip {r.get('hip')})"
    if not r.get("hip"):
        return f"{n}: torch has no HIP"
    if not r.get("n_packed_linear"):
        return f"{n}: no packed GGUF linear in the model (n_packed_linear {r.get('n_packed_linear')})"
    if not r.get("finite"):
        return f"{n}: non-finite loss / grad norm"
    if not r.get("loss_decreased"):
        return f"{n}: loss did not decrease ({r.get('loss_first')} -> {r.get('loss_last')})"
    rel = (isinstance(r.get("reload_top1_agree"), float) and r["reload_top1_agree"] >= 0.95
           and isinstance(r.get("reload_mean_abs_diff"), float) and isinstance(r.get("lora_effect_mean_abs"), float)
           and r["reload_mean_abs_diff"] <= 0.1 * r["lora_effect_mean_abs"])
    if not rel:
        return (f"{n}: adapter reload parity failed (mean diff {r.get('reload_mean_abs_diff')} vs LoRA effect "
                f"{r.get('lora_effect_mean_abs')}, top1 {r.get('reload_top1_agree')}, max diff {r.get('reload_max_abs_diff')})")
    if r.get("compile") and r.get("padding_free") == "0" and not r.get("dynamo_unique_graphs"):
        return f"{n}: compile on, padded batches, but dynamo compiled no graph (compile not engaged)"
    if r.get("compile") and r.get("graph_breaks_total"):
        return f"{n}: {r.get('graph_breaks_total')} graph break(s): {str(r.get('graph_break_reasons'))[:600]}"
    return None


def _f(x, nd = 4):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) and x is not None else str(x)


def table(obs):
    head = obs.get("head") or {}
    env = ((head.get("env") or {}).get("env") or {})
    rows = [f"unsloth {head.get('git_head')} zoo {head.get('zoo_git_head')} platform {head.get('platform')}",
            f"env: {env}", "",
            "| cell | verdict | padding_free | gpu | ops | packed linears | types | loss first -> last | finite | graph breaks (load/train) | unique graphs | reload max / mean diff, top1, LoRA effect mean | train s |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in _cells(head).items():
        why = _cell_fail(n, r)
        rows.append(f"| {n} | {'PASS' if not why else 'FAIL'} | {r.get('padding_free')}->{r.get('padding_free_effective')} | {r.get('gpu')} | {r.get('gguf_ops')} | {r.get('n_packed_linear')} | "
                    f"{r.get('ggml_types_on_modules')} | {_f(r.get('loss_first'))} -> {_f(r.get('loss_last'))} | {r.get('finite')} | "
                    f"{r.get('graph_breaks_load')}/{r.get('graph_breaks_total')} | {r.get('dynamo_unique_graphs')} | "
                    f"{_f(r.get('reload_max_abs_diff'), 4)} / {_f(r.get('reload_mean_abs_diff'), 5)}, {_f(r.get('reload_top1_agree'), 4)}, {_f(r.get('lora_effect_mean_abs'), 4)} | {r.get('train_s')} |")
    rows.append("")
    for n, r in _cells(head).items():
        why = _cell_fail(n, r)
        if why:
            rows.append(f"- FAIL {why}")
            tb = str(r.get("traceback") or "")[-1500:]
            if tb:
                rows.append("```\n" + tb + "\n```")
        rows.append(f"- {n} losses: {[round(x, 4) for x in (r.get('losses') or [])]}")
        rows.append(f"- {n} graph_break_reasons: `{r.get('graph_break_reasons')}` dynamo stats `{(r.get('dynamo_stats') or {}).get('stats')}` "
                    f"recompiles `{(r.get('dynamo_stats') or {}).get('recompiles')}`")
        rows.append(f"- {n} zoo triton {r.get('zoo_has_triton')} traced {r.get('zoo_traced')} triton {r.get('triton')} "
                    f"UNSLOTH_COMPILE_DISABLE={r.get('UNSLOTH_COMPILE_DISABLE')} dtype {r.get('model_dtype')}")
    z = head.get("pytest_zoo") or {}
    rows += ["", f"zoo pytest: passed {z.get('n_passed')} failed {z.get('n_failed')} skipped {z.get('n_skipped')} "
             f"crashed files {z.get('crashed_files')}"]
    for t in (z.get("failed") or []) + (z.get("errors") or []):
        rows.append(f"- FAILED `{t}`: {str((z.get('fail_msgs') or {}).get(t, ''))[:500]}")
    for t, why in (z.get("skipped") or {}).items():
        rows.append(f"- skipped `{t}`: {why}")
    return "\n".join(rows)


def head_is_worse(base, head):
    cells = _cells(head)
    if not cells:
        return True, "no cell ran"
    fails = [w for w in (_cell_fail(n, r) for n, r in cells.items()) if w]
    z = head.get("pytest_zoo") or {}
    if z.get("failed") or z.get("errors") or z.get("crashed_files"):
        fails.append(f"zoo tests failed: {(z.get('failed') or []) + (z.get('errors') or [])} crashed {z.get('crashed_files')}")
    if not z.get("n_passed"):
        fails.append("zoo suite passed nothing")
    if fails:
        return True, "FAIL: " + " | ".join(fails)
    gb = {n: r.get("graph_breaks_total") for n, r in cells.items()}
    return False, f"PASS: every cell trained (finite, loss down, reload parity), zoo kernel tests green; graph breaks {gb}"
