#!/usr/bin/env python3
"""Criteria for probes/vae_tile_graphs_probe.py on Windows ROCm: base captures a tile graph by default, head
captures none, both keep canvas bytes equal to eager; the off switch captures nothing on either."""

from __future__ import annotations

TITLE = "VAE canvas tile graphs on Windows ROCm, base versus head"
MODE = "differential"
NEEDS = ["gpu", "rocm", "windows"]


def _states(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _m(o: dict, mode: str) -> dict:
    return (o.get("modes") or {}).get(mode) or {}


def gates(obs: dict) -> list:
    out = []
    for name, o in _states(obs).items():
        d = _m(o, "default")
        out.append((f"{name}: Windows", d.get("platform") == "win32", str(d.get("platform"))))
        out.append((f"{name}: ROCm torch on a GPU", bool(d.get("hip")) and bool(d.get("cuda_available")),
                    f"{d.get('torch')} hip={d.get('hip')} {d.get('device')}"))
        for mode in ("default", "off"):
            r = _m(o, mode)
            out.append((f"{name}/{mode}: ran", not r.get("error") and r.get("decodes", 0) >= 5,
                        str(r.get("error") or r.get("decodes"))))
            out.append((f"{name}/{mode}: canvas bytes equal eager", bool(r.get("all_equal_eager")),
                        str(r.get("all_equal_eager"))))
        out.append((f"{name}: off switch captures nothing", _m(o, "off").get("captures") == 0,
                    str(_m(o, "off").get("captures"))))
    return out


def table(obs: dict) -> str:
    rows = ["| state | mode | arms | captures | replays | decided | bytes == eager |", "|---|---|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        for mode in ("default", "off"):
            r = _m(o, mode)
            rows.append(f"| {name} | {mode} | {r.get('arms')} | {r.get('captures')} | {r.get('replays')} | "
                        f"{r.get('decided')} | {r.get('all_equal_eager')} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> tuple:
    d = _m(base, "default")
    return (d.get("captures") or 0) > 0, f"base default arms={d.get('arms')} captures={d.get('captures')}"


def head_is_fixed(head: dict) -> tuple:
    d = _m(head, "default")
    ok = d.get("captures") == 0 and d.get("arms") == [] and bool(d.get("all_equal_eager"))
    return ok, f"head default arms={d.get('arms')} captures={d.get('captures')} equal={d.get('all_equal_eager')}"
