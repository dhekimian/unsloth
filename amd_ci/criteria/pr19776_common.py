"""Shared readers for the PR 19776 criteria (observations from probes/pr19776_probe.py)."""

from __future__ import annotations

TOL = 64  # MiB: rounding + available-RAM drift inside one call
REPORTER_AVAIL = 17002


def cell(o: dict, sc: str) -> dict:
    return ((o or {}).get("cells") or {}).get(sc) or {}


def call(o: dict, sc: str, i: int = 0) -> dict:
    calls = cell(o, sc).get("get_gpu_memory_torch") or []
    return calls[i] if len(calls) > i else {}


def usable(o: dict, sc: str, i: int = 0):
    rows = call(o, sc, i).get("value") or []
    return rows[0][1] if rows else None


def ram_cap_range(o: dict, sc: str, i: int = 0):
    r = call(o, sc, i).get("ram_cap_usable_mib")
    return (min(r), max(r)) if r else None


def mib(v):
    return None if v is None else int(v) // 2**20


def carve_free_from_readings(o: dict, sc: str):
    rd = cell(o, sc).get("readings") or {}
    reg = (rd.get("registry_carve_out_bytes") or {}).get("value")
    used = (rd.get("wddm_used_bytes") or {}).get("value")
    if reg is None or used is None:
        return None
    return max(0, int(reg) - int(used)) // 2**20


def reader_value(o: dict, sc: str):
    return ((cell(o, sc).get("readings") or {}).get("carve_out_free_mib_cold") or {}).get("value")


def reader_seconds(o: dict, sc: str):
    return ((cell(o, sc).get("readings") or {}).get("carve_out_free_mib_cold") or {}).get("seconds")


def pytest_failed(o: dict) -> list:
    p = (o or {}).get("pytest") or {}
    return sorted(set(p.get("failed", [])) | set(p.get("errors", [])))


def row_table(obs: dict, scenarios=("real", "ramhold", "reporter")) -> str:
    rows = [
        "| state | scenario | HIP free MiB | avail RAM MiB (before/after) | registry carve-out MiB | WDDM used MiB "
        "| reader MiB (s) | usable MiB call1/2/3 | RAM-cap usable | call s (1/2/3) | carve-out reads | PS spawns | "
        "select_gpus(30B Q4_K_M 17.3 GiB) | fit ctx |",
        "|" + "---|" * 15,
    ]
    for name in ("base", "head", "merge"):
        o = obs.get(name)
        if not o:
            continue
        for sc in scenarios:
            c = cell(o, sc)
            if not c:
                continue
            rd = c.get("readings") or {}
            calls = c.get("get_gpu_memory_torch") or []
            us = "/".join(str((x.get("value") or [[None, None]])[0][1]) if x.get("value") else "-" for x in calls)
            secs = "/".join(str(x.get("seconds")) for x in calls)
            c0 = calls[0] if calls else {}
            sz = c.get("sizing") or {}
            fit = (sz.get("fit_context_to_vram") or {}).get("value")
            rows.append(
                f"| {name} | {sc} | {c0.get('hip_free_mib')} | {c0.get('avail_before_mib')}/{c0.get('avail_after_mib')} "
                f"| {mib((rd.get('registry_carve_out_bytes') or {}).get('value'))} "
                f"| {mib((rd.get('wddm_used_bytes') or {}).get('value'))} "
                f"| {reader_value(o, sc)} ({reader_seconds(o, sc)}) | {us} | {c0.get('ram_cap_usable_mib')} | {secs} "
                f"| {c.get('carve_out_reads_total')} | {c.get('powershell_spawns_total')} "
                f"| {sz.get('select_gpus_gguf')} | {fit} |"
            )
    for name in ("base", "head", "merge"):
        o = obs.get(name)
        if not o:
            continue
        p = o.get("pytest") or {}
        rows.append("")
        rows.append(
            f"pytest {name}: rc={p.get('rc')} passed={p.get('n_passed')} failed={p.get('n_failed')} "
            f"skipped={p.get('n_skipped')} errors={p.get('n_error')} failing={pytest_failed(o) or 'none'} "
            f"absent={p.get('absent_at_this_state') or 'none'}"
        )
    return "\n".join(rows)
