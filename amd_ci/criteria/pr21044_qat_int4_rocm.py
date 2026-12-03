#!/usr/bin/env python3
"""Criteria (unsloth #21044, merged as aee11056ba, parent 9a4efafb7b): merged QAT-LoRA int8-int4 fake quant as one
Triton pass, which must stay off on ROCm (qat_int4.supported() is False there) so the eager torchao path runs.

Regression mode (post merge: base = parent, head = merge). The head is worse when, for any scheme:
  - it built at the base but not at the head, or ran at the base but raised at the head
  - fused calls with UNSLOTH_QAT_LORA_FUSED=1 or =0 are not 0 (ROCm must never take the Triton path)
  - outputs / grads with the flag on and off are not bitwise equal, or not finite
  - the head's output / grad hashes differ from the base's (the eager path is unchanged, so results must be identical)
or the torch.compile(fullgraph=True) int8-int4 leg ran at the base but fails / gains graph breaks / loses parity at the
head, or a pytest id that did not fail at the base fails or errors at the head (tests added by the PR judged alone).
A scheme torchao cannot build on this host at both states is reported as skipped, not judged; one that fails at the
same stage at both states is preexisting and reported in the table.
Gates: torchao QAT + peft importable; ROCm torch (hip set) with a GPU; each cell imported its own checkout's unsloth;
the head tree carries the new kernel and the base does not; pytest ran and collected at both states; at least
int8-int4 was measured at both states.
"""
from __future__ import annotations

TITLE = "unsloth #21044 (aee11056ba vs parent 9a4efafb7b): merged QAT-LoRA int4 symmetric Triton pass stays off on ROCm"
MODE = "regression"
NEEDS = ["rocm", "gpu", "windows", "nvidia", "exclusive_gpu"]
SCHEMES = ("int4", "int8-int4", "fp8-int4", "fp8-fp8")


def _cases(o):
    return ((o or {}).get("test") or {}).get("cases") or {}


def _cell(o, k):
    return ((o or {}).get("cells") or {}).get(k) or {}


def _imports(o):
    d = (o or {}).get("deps") or {}
    return d.get("after") or d.get("before") or {}


def _sch(o, s):
    return (_cell(o, "schemes").get("schemes") or {}).get(s) or {}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        im = _imports(o)
        out.append((f"{name} venv has torchao QAT + peft", bool(im.get("torchao_qat")) and bool(im.get("peft")),
                    f"torch {im.get('torch')} torchao {im.get('torchao')} peft {im.get('peft')} triton {im.get('triton')} "
                    f"{str(im.get('torchao_qat_error') or im.get('error') or '')[:200]}"))
        out.append((f"{name} ROCm torch with a GPU", bool(im.get("hip")) and bool(im.get("gpu")), f"hip {im.get('hip')} gpu {im.get('gpu')}"))
        ckp = str(o.get("checkout") or "").replace("\\", "/").lower()
        for leg in ("schemes", "compile"):
            c = _cell(o, leg)
            uf = str(c.get("unsloth_file") or "").replace("\\", "/").lower()
            out.append((f"{name} {leg} cell imported its own unsloth", bool(uf) and bool(ckp) and uf.startswith(ckp),
                        uf or f"stage {c.get('stage')} {str(c.get('error') or c.get('stderr_tail'))[-300:]}"))
        out.append((f"{name} new kernel presence matches the state", o.get("kernel_in_tree") is (name == "head"),
                    f"kernel_in_tree={o.get('kernel_in_tree')} commit {str(o.get('head_commit'))[:10]}"))
        t = o.get("test") or {}
        out.append((f"{name} pytest ran and collected", t.get("rc") in (0, 1, 5) and len(_cases(o)) > 0,
                    f"rc={t.get('rc')} cases={len(_cases(o))} {'' if _cases(o) else str(t.get('tail'))[-300:]}"))
        s = _sch(o, "int8-int4")
        out.append((f"{name} int8-int4 measured", s.get("stage") == "done", f"stage {s.get('stage')} {str(s.get('error') or '')[:300]}"))
    return out


def _scheme_problems(s, b, h):
    bad = []
    if h.get("stage") != "done":
        # Same failing stage at both states: build = torchao cannot build it here (skipped); run = preexisting.
        if b.get("stage") != h.get("stage"):
            bad.append(f"{s}: head stage {h.get('stage')} ({str(h.get('error'))[:200]}) vs base stage {b.get('stage')}")
        return bad
    if h.get("fused_calls_on") != 0 or h.get("fused_calls_off") != 0:
        bad.append(f"{s}: fused calls on ROCm (on {h.get('fused_calls_on')}, off {h.get('fused_calls_off')})")
    if h.get("bitwise_on_vs_off") is not True:
        bad.append(f"{s}: fused on vs off not bitwise equal")
    if h.get("finite") is not True:
        bad.append(f"{s}: non-finite output / grads")
    if b.get("stage") == "done":
        if (h.get("out_sha_on"), h.get("grad_sha_on")) != (b.get("out_sha_on"), b.get("grad_sha_on")):
            bad.append(f"{s}: head output/grad hashes differ from the base")
    return bad


def problems(base, head):
    bad = []
    for s in SCHEMES:
        bad += _scheme_problems(s, _sch(base, s), _sch(head, s))
    bc, hc = _cell(base, "compile").get("compile") or {}, _cell(head, "compile").get("compile") or {}
    if bc.get("stage") == "done":
        if hc.get("stage") != "done":
            bad.append(f"compile: head stage {hc.get('stage')} ({str(hc.get('error'))[:200]}) but base compiled")
        else:
            if hc.get("fused_calls") != 0:
                bad.append(f"compile: fused calls {hc.get('fused_calls')} on ROCm")
            if (hc.get("graph_breaks") or 0) > (bc.get("graph_breaks") or 0):
                bad.append(f"compile: graph breaks {bc.get('graph_breaks')} -> {hc.get('graph_breaks')}")
            if bc.get("out_bitwise_vs_eager") and not hc.get("out_bitwise_vs_eager"):
                bad.append("compile: head lost bitwise parity with eager")
            if hc.get("finite") is not True:
                bad.append("compile: non-finite output / grads")
    bcs, hcs = _cases(base), _cases(head)
    for t, c in hcs.items():
        if c.get("outcome") in ("failed", "error") and (bcs.get(t) or {}).get("outcome") not in ("failed", "error"):
            bad.append(f"test {t.split('::')[-1]} {c.get('outcome')} at head" + ("" if t in bcs else " (new test)"))
    return bad


def head_is_worse(base, head):
    p = problems(base, head)
    return (True, "; ".join(p)) if p else (False, "every scheme, the compile leg and the tests are no worse at the merge")


def table(obs):
    lines = ["| state | scheme | stage | fused on | fused off | fallbacks on/off | bitwise on/off | finite | out sha (on) | error |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name) or {}
        for s in SCHEMES:
            r = _sch(o, s)
            st = r.get("stage")
            if st == "build":
                st = "SKIPPED (cannot build)"
            lines.append(f"| {name} | {s} | {st} | {r.get('fused_calls_on')} | {r.get('fused_calls_off')} | "
                         f"{r.get('fallbacks_on')}/{r.get('fallbacks_off')} | {r.get('bitwise_on_vs_off')} | {r.get('finite')} | "
                         f"{r.get('out_sha_on')} | {' '.join(str(r.get('error') or '').split())[:200]} |")
    lines += ["", "| state | compile stage | graph breaks | unique graphs | fused calls | out bitwise vs eager | grad maxabs | finite | error |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        c = _cell(obs.get(name), "compile").get("compile") or {}
        lines.append(f"| {name} | {c.get('stage')} | {c.get('graph_breaks')} | {c.get('unique_graphs')} | {c.get('fused_calls')} | "
                     f"{c.get('out_bitwise_vs_eager')} | {c.get('grad_maxabs_vs_eager')} | {c.get('finite')} | "
                     f"{' '.join(str(c.get('error') or '').split())[:300]} |")
    lines.append("")
    for name in ("base", "head"):
        o = obs.get(name) or {}
        sc = _cell(o, "schemes")
        lines.append(f"- {name} versions: {sc.get('versions')}; qat_int4.supported(probe)={sc.get('qat_int4_supported_probe')} "
                     f"symmetric kernel present={sc.get('qat_int4_symmetric_kernel_present')}")
        cs = _cases(o)
        n = {k: sum(1 for c in cs.values() if c.get("outcome") == k) for k in ("passed", "failed", "error", "skipped")}
        lines.append(f"- {name} pytest {(o.get('test') or {}).get('present')}: {n}")
        for t, c in sorted(cs.items()):
            if c.get("outcome") in ("failed", "error"):
                lines.append(f"  - {c.get('outcome')} `{t}`: {' '.join(c.get('message', '').split())[:240]}")
        skips = sorted({' '.join(c.get('message', '').split())[:120] for c in cs.values() if c.get("outcome") == "skipped"})
        if skips:
            lines.append(f"  - skip reasons: {skips[:4]}")
    if obs.get("base") and obs.get("head"):
        p = problems(obs["base"], obs["head"])
        lines += ["", "Head problems: " + ("; ".join(p) if p else "none")]
    return "\n".join(lines)
