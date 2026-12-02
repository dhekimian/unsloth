#!/usr/bin/env python3
"""Criteria (regression) for probes/wnan_probe.py --base-plan ctl --head-plan ctl on LINUX gfx1151: the change must
leave Linux untouched. Rules fixed before the run: every arm loaded and rendered (gate); neither PAL_DISABLE_SDMA nor
AMD_SERIALIZE_COPY is set after Studio's imports in either state (gate); head is worse if any head render failed or
its pixel sha256 differs from the base render of the same prompt / seed."""

from __future__ import annotations

TITLE = "Linux gfx1151 Qwen-Image-2.1 1024 Auto: unchanged by the Windows ROCm runtime defaults"
MODE = "regression"
NEEDS = ["gpu", "rocm", "linux"]


def _arms(o):
    return (o or {}).get("arms") or {}


def _rows(rec):
    return list(rec.get("warm") or []) + list(rec.get("renders") or [])


def gates(obs: dict) -> list:
    out = []
    for st in ("base", "head"):
        o = obs.get(st) or {}
        out.append((f"{st}: gfx1151", str((o.get("env") or {}).get("arch") or "").startswith("gfx1151"), str(o.get("env"))))
        out.append((f"{st}: arms ran", bool(_arms(o)), str(list(_arms(o)))))
        for tag, rec in _arms(o).items():
            e = rec.get("runtime_env_after_import") or {}
            out.append((f"{st} {tag}: loaded and rendered", rec.get("load_s") is not None and bool(_rows(rec)),
                        f"verdict {rec.get('verdict')} renders {len(_rows(rec))} {(rec.get('error') or '')[:200]}"))
            out.append((f"{st} {tag}: no Windows runtime default set",
                        e.get("PAL_DISABLE_SDMA") is None and e.get("AMD_SERIALIZE_COPY") is None, str(e)))
    return out


def head_is_worse(base: dict, head: dict) -> tuple:
    b = {(r.get("arm"), x.get("i")): x for r in _arms(base).values() for x in _rows(r)}
    diff = []
    for r in _arms(head).values():
        for x in _rows(r):
            y = b.get((r.get("arm"), x.get("i")))
            if not x.get("ok") or y is None or x.get("sha") != y.get("sha"):
                diff.append((r.get("arm"), x.get("i"), str(x.get("sha"))[:12], str((y or {}).get("sha"))[:12]))
    return bool(diff), f"head renders differing from base: {diff}"


def table(obs: dict) -> str:
    L = []
    for st in ("base", "head"):
        o = obs.get(st) or {}
        L.append(f"[{st}] tree {o.get('tree_sha')} env {o.get('env')}")
        for tag, rec in _arms(o).items():
            rows = _rows(rec)
            L.append(f"{tag}: ok {[x.get('ok') for x in rows]} sha {[str(x.get('sha'))[:16] for x in rows]} "
                     f"walls {[x.get('wall_s') for x in rows]} env-after-import {rec.get('runtime_env_after_import')}")
        L.append(f"[{st}] psnr dB vs the Linux sweep render: {o.get('psnr')}")
    return "```\n" + "\n".join(L) + "\n```"
