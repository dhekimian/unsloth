"""Criteria: ggml-patches change must not break a Vulkan FLASH_ATTN_EXT case that passes at the base.

Pairs with probes/sd_vk_tbo_probe.py. Compared by test id. On Linux the head's forced flip runs (kvsep, direct)
must also be clean and must have compiled flip pipelines; on Windows the AMD driver guard must keep flip off.
"""
from __future__ import annotations

TITLE = "test-backend-ops FLASH_ATTN_EXT on Vulkan0, base versus head"
MODE = "regression"
NEEDS: list[str] = ["vulkan", "gpu"]


def _d(o):
    return (o or {}).get("default") or {}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        d = _d(o)
        out.append((f"{name} built and ran", not o.get("error") and d.get("rc") in (0, 1),
                    o.get("error") or f"rc={d.get('rc')} build_rc={o.get('build_rc')}"))
        out.append((f"{name} ran FA cases on Vulkan0", (d.get("n_ok", 0) + d.get("n_fail", 0)) > 0,
                    f"ok={d.get('n_ok')} fail={d.get('n_fail')} unsupported={d.get('n_unsupported')} device={d.get('device')}"))
        out.append((f"{name} glslc has coopmat", bool(o.get("coopmat_glslc")), str(o.get("coopmat_glslc"))))
    h = obs.get("head") or {}
    out.append(("head carries the flip shader", bool(h.get("has_flip_shader")), str(h.get("has_flip_shader"))))
    if h.get("os") == "linux":
        for k in ("force_flip", "force_flip_direct"):
            f = h.get(k) or {}
            out.append((f"head {k} compiled flip pipelines", bool(f.get("flip_pipelines")), str(f.get("flip_pipelines"))[:300]))
    return out


def table(obs: dict) -> str:
    rows = ["| state / run | rc | ok | fail | unsupported | flip pipelines | failing |", "|---|---|---|---|---|---|---|"]
    for name in ("base", "head", "merge"):
        o = obs.get(name)
        if not o:
            continue
        for k in ("default", "force_flip", "force_flip_direct"):
            d = o.get(k)
            if not d:
                continue
            fails = ", ".join(f"`{x[:120]}`" for x in d.get("failed", [])[:8]) or "none"
            rows.append(f"| {name} / {k} | {d.get('rc')} | {d.get('n_ok')} | {d.get('n_fail')} | {d.get('n_unsupported')} "
                        f"| {len(d.get('flip_pipelines', []))} | {fails} |")
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    b, h = set(_d(base).get("failed", [])), set(_d(head).get("failed", []))
    probs = []
    new = sorted(h - b)
    if new:
        probs.append(f"{len(new)} newly failing: " + ", ".join(new[:5]))
    if _d(head).get("n_ok", 0) < _d(base).get("n_ok", 0) - len(b - h) and not new:
        probs.append(f"fewer passing at head ({_d(head).get('n_ok')} vs {_d(base).get('n_ok')})")
    if _d(head).get("bad"):
        probs.append("Vulkan errors: " + "; ".join(_d(head)["bad"][:3]))
    if head.get("os") == "windows" and _d(head).get("flip_pipelines"):
        probs.append("flip compiled on the AMD Windows driver: " + ", ".join(_d(head)["flip_pipelines"][:3]))
    for k in ("force_flip", "force_flip_direct"):
        f = head.get(k)
        if f and (f.get("n_fail") or f.get("rc") not in (0,) or f.get("bad")):
            probs.append(f"{k}: rc={f.get('rc')} fail={f.get('n_fail')} " + ", ".join(f.get("failed", [])[:3]))
    if probs:
        return True, "; ".join(probs)
    return False, (f"no FA case passing at base fails at head (base ok={_d(base).get('n_ok')}, head ok={_d(head).get('n_ok')}; "
                   f"head default flip pipelines={len(_d(head).get('flip_pipelines', []))})")
