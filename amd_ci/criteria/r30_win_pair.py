#!/usr/bin/env python3
"""Criteria: Windows ROCm (gfx1151) LTX-2.5 text-encoder worker wide-head SDPA guard + MiniMax-H3-Image Auto scheme under
the torchao stub (judges probes/r30_win_pair_probe.py).

base_shows_defect: either the LTX-2.5 TE worker's embeddings (no guard) are non-finite or off the math backend by
relative L2 > 0.3, or H3-Image Auto picks a torchao scheme under the stub and the int8 path calls the stub's quantize_.
head_is_fixed: the worker installs the guard, every head-512 attention op it ran is math, its embeddings are finite and
within 0.15 relative L2 of the math backend (the bf16 spread of fused head-256 layers), and H3-Image Auto resolves bf16
("torchao unavailable") without any stub quantize_ call.
"""

from __future__ import annotations

TITLE = "gfx1151 Windows: LTX-2.5 TE worker wide-head SDPA guard + H3-Image Auto scheme under the torchao stub"
MODE = "differential"
NEEDS = ["gpu", "rocm", "windows", "windows_rocm_wddm", "linux", "nvidia", "discrete_gpu"]

BAD_REL = 0.3
GOOD_REL = 0.15


def _t(o, name):
    return (o or {}).get(name) or {}


def _wide_ops(o):
    ops = _t(o, "ltx_te").get("sdpa_ops") or {}
    return {k.split("@")[0]: v for k, v in ops.items() if k.endswith("@512")}


def ltx_wrong(o):
    enc = _t(o, "ltx_te").get("encodes") or []
    if not enc:
        return None, "no encodes"
    bad = [e for e in enc if not e.get("finite") or e.get("rel_l2_vs_math", 1e30) > BAD_REL]
    return bool(bad), "; ".join(f"len {e['max_len']}: finite {e['finite']} rel {e['rel_l2_vs_math']:.4g}" for e in enc)


def ltx_right(o):
    enc = _t(o, "ltx_te").get("encodes") or []
    ops = _wide_ops(o)
    ok = (bool(enc) and all(e.get("finite") and e.get("rel_l2_vs_math", 1e30) <= GOOD_REL for e in enc)
          and bool(ops) and set(ops) == {"_scaled_dot_product_attention_math"}
          and bool(_t(o, "ltx_te").get("guard_installed")))
    return ok


def h3_wrong(o):
    h = _t(o, "h3_scheme")
    return bool(h.get("quantize_attempted")) and int(h.get("stub_quantize_calls") or 0) > 0


def h3_right(o):
    h = _t(o, "h3_scheme")
    auto = h.get("auto") or []
    return (bool(auto) and all(a.get("scheme") is None and "torchao unavailable" in str(a.get("reason")) for a in auto)
            and int(h.get("stub_quantize_calls") or 0) == 0)


def gates(obs):
    b, h = obs.get("base") or {}, obs.get("head") or {}
    out = []
    for name, o in (("base", b), ("head", h)):
        for task in ("ltx_te", "h3_scheme"):
            t = _t(o, task)
            out.append((f"{name} {task} ran from its own checkout",
                        bool(t.get("ok")) and bool(t.get("module_in_checkout")),
                        f"ok {t.get('ok')} in_checkout {t.get('module_in_checkout')} {t.get('error') or t.get('worker_error') or ''}"[:300]))
        t = _t(o, "ltx_te")
        out.append((f"{name} on Windows ROCm gfx1151",
                    t.get("platform") == "win32" and bool(t.get("hip")) and t.get("arch") == "gfx1151",
                    f"{t.get('platform')} {t.get('torch')} hip {t.get('hip')} {t.get('arch')}"))
        out.append((f"{name}: the torchao stub is what H3-Image sees",
                    bool(_t(o, "h3_scheme").get("torchao_stubbed")), str(_t(o, "h3_scheme").get("torchao_stubbed"))))
        out.append((f"{name}: a head-512 attention op ran (the path under test was reached)",
                    bool(_wide_ops(o)), str(_t(o, "ltx_te").get("sdpa_ops"))))
    out.append(("head installs the guard, base does not",
                bool(_t(h, "ltx_te").get("guard_installed")) and not _t(b, "ltx_te").get("guard_installed"),
                f"head {_t(h, 'ltx_te').get('guard_installed')} base {_t(b, 'ltx_te').get('guard_installed')}"))
    return out


def base_shows_defect(base):
    lw, ld = ltx_wrong(base)
    hw = h3_wrong(base)
    return (bool(lw) or hw,
            f"LTX TE wrong {lw} ({ld}); wide ops {_wide_ops(base)}; H3 auto {_t(base, 'h3_scheme').get('auto')} "
            f"stub quantize_ calls {_t(base, 'h3_scheme').get('stub_quantize_calls')} "
            f"outcome {_t(base, 'h3_scheme').get('quantize_outcome')}")


def head_is_fixed(head):
    lw, ld = ltx_wrong(head)
    return (ltx_right(head) and h3_right(head),
            f"LTX TE right {ltx_right(head)} ({ld}); wide ops {_wide_ops(head)}; H3 right {h3_right(head)} "
            f"auto {_t(head, 'h3_scheme').get('auto')} stub calls {_t(head, 'h3_scheme').get('stub_quantize_calls')}")


def table(obs):
    rows = ["| state | guard | head-512 ops | encode len: finite / rel L2 vs math | H3 auto picks | stub quantize_ calls | "
            "quantize outcome |", "|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name)
        if not o:
            continue
        lt, h3 = _t(o, "ltx_te"), _t(o, "h3_scheme")
        enc = "; ".join(f"{e['max_len']}: {e['finite']} / {e['rel_l2_vs_math']:.4g}" for e in lt.get("encodes") or [])
        picks = "; ".join(f"{a['vram_gb']} GB -> {a['scheme']} ({a['reason']})" for a in h3.get("auto") or [])
        rows.append(f"| {name} | {lt.get('guard_installed')} | {_wide_ops(o)} | {enc} | {picks} | "
                    f"{h3.get('stub_quantize_calls')} | {h3.get('quantize_outcome')} |")
    return "\n".join(rows)
